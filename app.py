import html
import json
import os
import re

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from groq import APIError, Groq


load_dotenv()
st.set_page_config(page_title="HomeFinder AI", page_icon="🏡", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(__file__), "synthetic_real_estate_listings.csv")
MODEL = "llama-3.3-70b-versatile"
FILTER_KEYS = {
    "city",
    "locality",
    "property_type",
    "min_price_inr",
    "max_price_inr",
    "min_bedrooms",
    "max_bedrooms",
    "min_bathrooms",
    "max_bathrooms",
    "min_area_sqft",
    "max_area_sqft",
    "furnishing",
    "min_parking_spaces",
    "amenities",
    "availability_status",
}
NUMERIC_FILTERS = {
    "min_price_inr",
    "max_price_inr",
    "min_bedrooms",
    "max_bedrooms",
    "min_bathrooms",
    "max_bathrooms",
    "min_area_sqft",
    "max_area_sqft",
    "min_parking_spaces",
}
TEXT_FILTERS = {
    "city",
    "locality",
    "property_type",
    "furnishing",
    "availability_status",
}


@st.cache_data
def load_listings():
    listings = pd.read_csv(DATA_PATH)
    required_columns = {
        "listing_id",
        "property_type",
        "city",
        "locality",
        "price_inr",
        "bedrooms",
        "bathrooms",
        "area_sqft",
        "furnishing",
        "parking_spaces",
        "amenities",
        "availability_status",
    }
    missing_columns = required_columns.difference(listings.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}")

    listings["price_per_sqft_inr"] = listings["price_inr"] / listings["area_sqft"]
    return listings


def get_groq_client():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Set the GROQ_API_KEY environment variable before using the AI features.")
    return Groq(api_key=api_key)


def extract_json_object(response_text):
    cleaned = response_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end < start:
        raise ValueError("The AI did not return a JSON filter object. Please try a more specific request.")
    try:
        result = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as error:
        raise ValueError("The AI returned invalid JSON filters. Please try again.") from error
    if not isinstance(result, dict):
        raise ValueError("The AI response must be a JSON object of listing filters.")
    return result


def normalize_filters(raw_filters):
    filters = {}
    for key, value in raw_filters.items():
        if key not in FILTER_KEYS:
            continue
        if value is None or value == "":
            continue
        if key in NUMERIC_FILTERS:
            if isinstance(value, bool):
                raise ValueError(f"The AI returned an invalid numeric value for {key}.")
            try:
                filters[key] = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"The AI returned an invalid numeric value for {key}.") from error
        elif key in TEXT_FILTERS:
            if not isinstance(value, str):
                raise ValueError(f"The AI returned an invalid text value for {key}.")
            filters[key] = value.strip()
        elif key == "amenities":
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise ValueError("The AI returned invalid amenity filters.")
            filters[key] = [item.strip() for item in value if item.strip()]
    return filters


def extract_buyer_filters(client, requirements):
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Convert a home buyer's sentence into JSON filters for a property listing dataset. "
                    "Return only a JSON object. Use only these keys: city, locality, property_type, "
                    "min_price_inr, max_price_inr, min_bedrooms, max_bedrooms, min_bathrooms, "
                    "max_bathrooms, min_area_sqft, max_area_sqft, furnishing, min_parking_spaces, "
                    "amenities, availability_status. Use null for unspecified scalar filters and [] "
                    "for unspecified amenities. Convert crore/lakh amounts to INR. Infer no requirements "
                    "that the buyer did not state."
                ),
            },
            {"role": "user", "content": requirements},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("The AI returned an empty filter response. Please try again.")
    return normalize_filters(extract_json_object(content))


def filter_listings(listings, filters):
    matches = listings.copy()
    column_for_filter = {
        "min_price_inr": "price_inr",
        "max_price_inr": "price_inr",
        "min_bedrooms": "bedrooms",
        "max_bedrooms": "bedrooms",
        "min_bathrooms": "bathrooms",
        "max_bathrooms": "bathrooms",
        "min_area_sqft": "area_sqft",
        "max_area_sqft": "area_sqft",
        "min_parking_spaces": "parking_spaces",
    }
    for key in ("city", "locality", "property_type", "furnishing", "availability_status"):
        if key in filters:
            matches = matches[
                matches[key].astype(str).str.contains(filters[key], case=False, na=False, regex=False)
            ]
    for key in ("min_price_inr", "min_bedrooms", "min_bathrooms", "min_area_sqft", "min_parking_spaces"):
        if key in filters:
            matches = matches[matches[column_for_filter[key]] >= filters[key]]
    for key in ("max_price_inr", "max_bedrooms", "max_bathrooms", "max_area_sqft"):
        if key in filters:
            matches = matches[matches[column_for_filter[key]] <= filters[key]]
    for amenity in filters.get("amenities", []):
        matches = matches[matches["amenities"].str.contains(amenity, case=False, na=False, regex=False)]
    return matches


def generate_listing_description(client, listing):
    property_details = {
        "property_type": listing["property_type"],
        "city": listing["city"],
        "locality": listing["locality"],
        "price_inr": int(listing["price_inr"]),
        "bedrooms": int(listing["bedrooms"]),
        "bathrooms": int(listing["bathrooms"]),
        "area_sqft": int(listing["area_sqft"]),
        "furnishing": listing["furnishing"],
        "parking_spaces": int(listing["parking_spaces"]),
        "amenities": [item.strip() for item in str(listing["amenities"]).split(";") if item.strip()],
        "property_age_years": int(listing["property_age_years"]),
        "availability_status": listing["availability_status"],
    }
    messages = [
        {
            "role": "system",
            "content": (
                "Write a natural, appealing real-estate listing description using only the supplied facts. "
                "Return exactly 70 words, with no title, preamble, or word count. Do not invent details."
            ),
        },
        {"role": "user", "content": json.dumps(property_details, ensure_ascii=False)},
    ]

    for attempt in range(2):
        response = client.chat.completions.create(
            model=MODEL,
            temperature=0.4,
            max_tokens=160,
            messages=messages,
        )
        description = (response.choices[0].message.content or "").strip().strip('"')
        if len(description.split()) == 70:
            return description
        messages.append({"role": "assistant", "content": description})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"This has {len(description.split())} words. Rewrite it as exactly 70 words, "
                    "using only the supplied property facts. Return only the description."
                ),
            }
        )
    raise ValueError("The AI could not produce a description of exactly 70 words. Please try again.")


def price_comparison(listings, listing):
    same_locality = listings[
        listings["locality"].str.casefold() == str(listing["locality"]).casefold()
    ]
    if len(same_locality) > 1:
        average = same_locality["price_per_sqft_inr"].mean()
        benchmark = f"{listing['locality']} locality average"
    else:
        same_city = listings[listings["city"].str.casefold() == str(listing["city"]).casefold()]
        average = same_city["price_per_sqft_inr"].mean()
        benchmark = f"{listing['city']} city average (locality has only one sample)"

    price_per_sqft = listing["price_per_sqft_inr"]
    difference = price_per_sqft - average
    if abs(difference) < 0.01:
        explanation = f"This listing is approximately at the {benchmark}: ₹{average:,.0f}/sq ft."
    elif difference > 0:
        explanation = (
            f"This listing is ₹{difference:,.0f}/sq ft ({difference / average:.1%}) above "
            f"the {benchmark} of ₹{average:,.0f}/sq ft."
        )
    else:
        explanation = (
            f"This listing is ₹{abs(difference):,.0f}/sq ft ({abs(difference) / average:.1%}) below "
            f"the {benchmark} of ₹{average:,.0f}/sq ft."
        )
    return explanation


def render_listing_card(listing):
    amenities = html.escape(", ".join(str(listing["amenities"]).split(";")))
    st.markdown(
        f"""
        <div class="listing-card">
          <div class="listing-heading">{html.escape(str(listing["property_type"]))} · {html.escape(str(listing["locality"]))}</div>
          <div class="listing-location">{html.escape(str(listing["city"]))} · {html.escape(str(listing["availability_status"]))}</div>
          <div class="listing-price">₹{listing["price_inr"]:,.0f}</div>
          <div class="listing-details">{int(listing["bedrooms"])} bed · {int(listing["bathrooms"])} bath · {int(listing["area_sqft"]):,} sq ft</div>
          <div class="listing-rate">₹{listing["price_per_sqft_inr"]:,.0f} / sq ft</div>
          <div class="listing-amenities">{amenities}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <style>
    .listing-card { border: 1px solid #dfe5ec; border-radius: 12px; padding: 18px;
      margin: 0 0 16px; background: #fff; min-height: 205px; }
    .listing-heading { font-size: 19px; font-weight: 700; color: #172b4d; }
    .listing-location, .listing-details, .listing-amenities { color: #58677c; margin-top: 7px; }
    .listing-price { font-size: 23px; font-weight: 700; margin-top: 12px; color: #176b55; }
    .listing-rate { font-weight: 600; color: #344563; margin-top: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("HomeFinder AI")
st.caption("Explore synthetic property listings and find homes that fit your needs.")

try:
    listings = load_listings()
except (OSError, pd.errors.ParserError, ValueError) as error:
    st.error(f"Could not load the property dataset: {error}")
    st.stop()

st.subheader("Find a property")
requirements = st.text_input(
    "Describe what you're looking for",
    placeholder="e.g. A furnished 3-bedroom apartment in Bengaluru under 1 crore with a gym",
)

if st.button("Find matching listings", type="primary", disabled=not requirements.strip()):
    try:
        client = get_groq_client()
        with st.spinner("Extracting your requirements..."):
            st.session_state["buyer_filters"] = extract_buyer_filters(client, requirements)
        st.session_state.pop("ai_error", None)
    except (APIError, ValueError) as error:
        st.session_state["ai_error"] = str(error)

if st.session_state.get("ai_error"):
    st.error(st.session_state["ai_error"])

active_filters = st.session_state.get("buyer_filters", {})
if active_filters:
    st.markdown("**Extracted filters**")
    st.json(active_filters)

filtered_listings = filter_listings(listings, active_filters)
st.subheader(f"Matching listings ({len(filtered_listings)})")
if filtered_listings.empty:
    st.info("No listings match these requirements. Try changing your description.")
else:
    cards = st.columns(2)
    for index, (_, property_listing) in enumerate(filtered_listings.iterrows()):
        with cards[index % 2]:
            render_listing_card(property_listing)

    st.subheader("Listing insights and description")
    selected_id = st.selectbox(
        "Select a listing",
        filtered_listings["listing_id"].tolist(),
        format_func=lambda listing_id: (
            f"{listing_id} — "
            f"{filtered_listings.loc[filtered_listings['listing_id'] == listing_id, 'property_type'].iloc[0]}, "
            f"{filtered_listings.loc[filtered_listings['listing_id'] == listing_id, 'locality'].iloc[0]}"
        ),
    )
    selected_listing = filtered_listings.loc[filtered_listings["listing_id"] == selected_id].iloc[0]
    st.info(price_comparison(listings, selected_listing))

    if st.button("Generate 70-word description"):
        try:
            client = get_groq_client()
            with st.spinner("Writing the listing description..."):
                st.session_state["generated_description"] = generate_listing_description(
                    client, selected_listing
                )
                st.session_state["description_listing_id"] = selected_id
            st.session_state.pop("description_error", None)
        except (APIError, ValueError) as error:
            st.session_state["description_error"] = str(error)

    if st.session_state.get("description_error"):
        st.error(st.session_state["description_error"])

    description = st.session_state.get("generated_description")
    if description and st.session_state.get("description_listing_id") == selected_id:
        st.text_area("Generated description (70 words)", value=description, height=150, disabled=True)
        escaped_description = html.escape(description, quote=True)
        components.html(
            f"""
            <button id="copy-description" style="padding:8px 14px;cursor:pointer;">
              Copy description
            </button>
            <span id="copy-status" aria-live="polite" style="margin-left:10px;"></span>
            <textarea id="description-text" style="position:fixed;left:-9999px;">{escaped_description}</textarea>
            <script>
              const button = document.getElementById("copy-description");
              const text = document.getElementById("description-text");
              const status = document.getElementById("copy-status");
              button.addEventListener("click", async () => {{
                try {{
                  await navigator.clipboard.writeText(text.value);
                }} catch (error) {{
                  text.select();
                  document.execCommand("copy");
                }}
                status.textContent = "Copied!";
              }});
            </script>
            """,
            height=45,
        )
