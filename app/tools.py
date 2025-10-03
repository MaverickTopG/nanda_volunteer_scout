import httpx, re
from bs4 import BeautifulSoup
from readability import Document
from urllib.parse import urljoin, urlparse

def _get_clean_text(html_content: str) -> str:
    """Uses readability to extract and clean main text from HTML."""
    doc = Document(html_content)
    html = doc.summary(html_partial=True)
    text = BeautifulSoup(html, "html.parser").get_text("\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", text).strip()

def deep_fetch_text(url: str, max_links: int = 5) -> str:
    """
    Fetches the main content text from a given URL, then finds relevant internal
    links (like 'about', 'contact'), fetches their content, and returns all
    the text combined.
    """
    print(f"INFO: Starting deep fetch for {url}")
    all_text = []
    visited_urls = set()
    
    # Use a client session to reuse connections
    with httpx.Client(follow_redirects=True, timeout=15, headers={"User-Agent": "VolunteerScout/1.0"}) as client:
        # First, fetch the main page
        try:
            main_response = client.get(url)
            main_response.raise_for_status()
            main_content_html = main_response.text
            all_text.append(_get_clean_text(main_content_html))
            visited_urls.add(url)
            print(f"  - Fetched main page: {url}")
        except httpx.RequestError as e:
            return f"Error fetching main URL {url}: {e}"

        # Find relevant links on the main page
        soup = BeautifulSoup(main_content_html, "html.parser")
        base_domain = urlparse(url).netloc
        
        relevant_links = set()
        keywords = ['about', 'contact', 'volunteer', 'mission', 'opportunities', 'careers']
        
        for a_tag in soup.find_all('a', href=True):
            link_url = a_tag['href']
            if any(keyword in link_url.lower() for keyword in keywords):
                full_url = urljoin(url, link_url)
                # Only visit links on the same domain and that haven't been visited
                if urlparse(full_url).netloc == base_domain and full_url not in visited_urls:
                    relevant_links.add(full_url)

        # Fetch content from the relevant links
        links_to_fetch = list(relevant_links)[:max_links]
        if links_to_fetch:
            print(f"  - Found {len(links_to_fetch)} relevant links to crawl: {links_to_fetch}")

        for link in links_to_fetch:
            if link not in visited_urls:
                try:
                    response = client.get(link)
                    response.raise_for_status()
                    all_text.append(_get_clean_text(response.text))
                    visited_urls.add(link)
                    print(f"  - Fetched sub-page: {link}")
                except httpx.RequestError:
                    print(f"  - WARN: Failed to fetch sub-page {link}")

    print(f"INFO: Deep fetch completed. Total pages fetched: {len(visited_urls)}")
    return "\n\n---" + "-" * 5 + "---" + "\n\n".join(all_text)