import re
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from requests_html import HTMLSession

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0)"
        " AppleWebKit/537.36 (KHTML, like Gecko)"
        " Chrome/120.0 Safari/537.36"
    )
}

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = text.replace("\xa0", " ")
    return text.strip()


def fetch_text_from_url(url: str):
    """Fetch readable text from any given webpage"""
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "footer", "nav", "header"]):
            tag.decompose()
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = " ".join(paragraphs)
        return clean_text(text), response.url
    except Exception as e:
        print(f"[Fetcher] Error fetching {url}: {e}")
        return "", url


def fetch_policy_from_play_store(app_id: str):
    """Fetch linked privacy policy from a Play Store app"""
    try:
        play_url = f"https://play.google.com/store/apps/details?id={app_id}&hl=en&gl=US"
        r = requests.get(play_url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")

        policy_link = None
        for a in soup.find_all("a", href=True):
            if "privacy" in a["href"].lower():
                policy_link = a["href"]
                break

        if not policy_link:
            print(f"[Fetcher] Privacy policy not found for {app_id}")
            return "", play_url

        if not policy_link.startswith("http"):
            policy_link = urljoin(play_url, policy_link)

        text, final = fetch_text_from_url(policy_link)
        return text, final
    except Exception as e:
        print(f"[Fetcher] Error fetching Play Store policy: {e}")
        return "", None


def fetch_policy_from_app_store(app_id: str):
    """Fetch linked privacy policy from an App Store app (handles dynamic pages)"""
    try:
        appstore_url = f"https://apps.apple.com/app/id{app_id}"
        print(f"[Fetcher] Fetching App Store policy from {appstore_url}")

        session = HTMLSession()
        r = session.get(appstore_url, headers=HEADERS, timeout=15)
        r.html.render(timeout=20, sleep=2)  # Executes JS
        html = r.html.html

        soup = BeautifulSoup(html, "html.parser")
        policy_link = None
        for a in soup.find_all("a", href=True):
            if "privacy" in a["href"].lower():
                policy_link = a["href"]
                break

        if not policy_link:
            print(f"[Fetcher] Privacy policy link not found for {app_id}")
            return "", appstore_url

        if not policy_link.startswith("http"):
            policy_link = urljoin(appstore_url, policy_link)

        text, final = fetch_text_from_url(policy_link)
        return text, final
    except Exception as e:
        print(f"[Fetcher] Error fetching App Store policy: {e}")
        return "", None