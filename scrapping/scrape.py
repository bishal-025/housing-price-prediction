import requests
from bs4 import BeautifulSoup
import json
import csv

# --- Configuration ---
# Example URL for an Apartments.com detail page
URL = "https://www.apartmeants.com/huntsville-al/"

HEADERS = {
    # Keep the User-Agent to mimic a real browser
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept-Language': 'en-US,en;q=0.9',
}

def scrape_price_data(url):
    """Fetches and parses price and unit data from a single property detail page."""
    print(f"Fetching unit data from: {url}")
    
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return [], "N/A" # Return empty list and 'N/A' name on failure

    soup = BeautifulSoup(response.text, 'html.parser')
    
    # Get Property Name for reference
    property_name = soup.find('h1').text.strip() if soup.find('h1') else 'N/A'

    # --- Unit Pricing Table Extraction ---
    unit_details = []
    
    # 1. FIND THE TABLE ROWS: Look for common class names for unit rows.
    # The actual class name on Apartments.com is often dynamic, but might contain 'unit' or 'row'.
    unit_rows = soup.find_all('tr', class_=lambda c: c and ('rentalGridRow' in c or 'unitRow' in c))
    
    print(f"Found {len(unit_rows)} potential unit rows.")

    for row in unit_rows:
        unit = {'Property_Name': property_name, 'URL': url}
        
        # 2. TARGET SPECIFIC COLUMNS WITHIN THE ROW
        
        # NOTE: These selectors are illustrative and must be verified via F12 inspection.
        # Apartments.com often uses 'data-column-name' attributes or specific classes.
        
        try:
            # Look for the cell containing the rent price
            rent_cell = row.find('td', class_=lambda c: c and ('rent' in c.lower()))
            unit['Rent'] = rent_cell.text.strip().replace('$', '').replace(',', '') if rent_cell else "N/A"
            
            # Look for the beds/baths/sqft cells
            beds_cell = row.find('td', class_=lambda c: c and ('beds' in c.lower()))
            baths_cell = row.find('td', class_=lambda c: c and ('baths' in c.lower()))
            sqft_cell = row.find('td', class_=lambda c: c and ('sqft' in c.lower()))
            
            unit['Beds'] = beds_cell.text.strip() if beds_cell else "N/A"
            unit['Baths'] = baths_cell.text.strip() if baths_cell else "N/A"
            unit['SqFt'] = sqft_cell.text.strip().replace(',', '') if sqft_cell else "N/A"
            
            # Skip rows where no price is found (e.g., header rows or non-unit rows)
            if unit['Rent'] != "N/A":
                unit_details.append(unit)
                
        except Exception:
            # Skip this row if parsing fails
            continue

    return unit_details, property_name

def save_to_csv(data, filename="alabama_pricing_data.csv"):
    """Saves the scraped unit data to a CSV file."""
    if not data:
        print("No unit data to save.")
        return

    # Define consistent columns for the prediction model
    keys = ['Property_Name', 'Beds', 'Baths', 'SqFt', 'Rent', 'URL']
    
    with open(filename, 'w', newline='', encoding='utf-8') as output_file:
        dict_writer = csv.DictWriter(output_file, keys)
        dict_writer.writeheader()
        dict_writer.writerows(data)
    print(f"\n✅ Successfully saved {len(data)} unit prices to {filename}")


if __name__ == "__main__":
    
    # --- Run the scraper ---
    unit_data, name = scrape_price_data(URL)
    
    # --- Display Results ---
    if unit_data:
        print("\n--- Price Data Summary ---")
        print(f"Property: **{name}**")
        print(f"Total Unit Types Found: {len(unit_data)}")
        print("\nFirst 3 Price Points:")
        for item in unit_data[:3]: 
            print(f"  - {item['Beds']} Bed / {item['Baths']} Bath ({item['SqFt']} sqft): ${item['Rent']}")
        
        # --- Save to file ---
        save_to_csv(unit_data)
    else:
        print("Scraping failed or no price data was extracted.")