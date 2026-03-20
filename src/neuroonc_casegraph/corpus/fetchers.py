"""Remote data clients for public neuro-oncology text sources."""

from __future__ import annotations

import hashlib
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

import requests
from bs4 import BeautifulSoup

from neuroonc_casegraph.schemas import CaseDocument

NCBI_SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
CLINICAL_TRIALS_URL = "https://clinicaltrials.gov/api/v2/studies"
MEDPIX_SEARCH_URL = "https://medpix.nlm.nih.gov/search"
USER_AGENT = "neuroonc-casegraph/0.1 (research-use only)"


def _stable_id(prefix: str, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}:{digest}"


def _chunk(items: list[str], chunk_size: int) -> list[list[str]]:
    return [items[index : index + chunk_size] for index in range(0, len(items), chunk_size)]


@dataclass
class BaseClient:
    """Small helper around requests with a consistent user agent."""

    timeout: int = 30

    def __post_init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def _get(self, url: str, **kwargs: Any) -> requests.Response:
        response = self.session.get(url, timeout=self.timeout, **kwargs)
        response.raise_for_status()
        return response


class PubMedClient(BaseClient):
    """Fetch PubMed abstracts through E-utilities."""

    def search(self, query: str, retmax: int = 25) -> list[str]:
        params = {
            "db": "pubmed",
            "retmode": "json",
            "retmax": retmax,
            "term": query,
        }
        api_key = os.getenv("NCBI_API_KEY")
        email = os.getenv("NCBI_EMAIL")
        if api_key:
            params["api_key"] = api_key
        if email:
            params["email"] = email
        payload = self._get(NCBI_SEARCH_URL, params=params).json()
        return payload.get("esearchresult", {}).get("idlist", [])

    def fetch(self, pmids: list[str], label: str) -> list[CaseDocument]:
        if not pmids:
            return []
        params = {"db": "pubmed", "retmode": "xml", "id": ",".join(pmids)}
        root = ET.fromstring(self._get(NCBI_FETCH_URL, params=params).text)
        documents: list[CaseDocument] = []
        for article in root.findall(".//PubmedArticle"):
            pmid = article.findtext(".//PMID") or _stable_id("pubmed", ET.tostring(article, encoding="unicode"))
            title = article.findtext(".//ArticleTitle", default="").strip()
            abstract_chunks = [
                "".join(node.itertext()).strip()
                for node in article.findall(".//Abstract/AbstractText")
                if "".join(node.itertext()).strip()
            ]
            abstract = "\n".join(abstract_chunks).strip()
            text = "\n\n".join(part for part in [title, abstract] if part)
            if not text:
                continue
            documents.append(
                CaseDocument(
                    doc_id=f"pubmed:{pmid}",
                    source="pubmed",
                    label=label,
                    title=title or None,
                    text=text,
                    abstract=abstract or None,
                    source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    metadata={"pmid": pmid, "query_label": label},
                )
            )
        return documents

    def fetch_query(self, query: str, label: str, retmax: int = 25) -> list[CaseDocument]:
        return self.fetch(self.search(query, retmax=retmax), label=label)


class PMCClient(BaseClient):
    """Fetch PMC full text where available."""

    def search(self, query: str, retmax: int = 10) -> list[str]:
        params = {"db": "pmc", "retmode": "json", "retmax": retmax, "term": query}
        payload = self._get(NCBI_SEARCH_URL, params=params).json()
        return payload.get("esearchresult", {}).get("idlist", [])

    def fetch(self, pmcids: list[str], label: str) -> list[CaseDocument]:
        if not pmcids:
            return []
        documents: list[CaseDocument] = []
        for batch in _chunk(pmcids, chunk_size=10):
            try:
                documents.extend(self._fetch_pmc_batch(batch, label=label))
            except Exception:
                if len(batch) == 1:
                    continue
                for single in batch:
                    try:
                        documents.extend(self._fetch_pmc_batch([single], label=label))
                    except Exception:
                        continue
        return documents

    def _fetch_pmc_batch(self, pmcids: list[str], label: str) -> list[CaseDocument]:
        """Fetch a PMC id batch, used by the batch and fallback paths."""
        params = {"db": "pmc", "retmode": "xml", "id": ",".join(pmcids)}
        root = ET.fromstring(self._get(NCBI_FETCH_URL, params=params).text)
        documents: list[CaseDocument] = []
        for article in root.findall(".//article"):
            pmcid = article.findtext(".//article-id[@pub-id-type='pmcid']")
            title = article.findtext(".//article-title", default="").strip()
            abstract_parts = [
                "".join(node.itertext()).strip()
                for node in article.findall(".//abstract//p")
                if "".join(node.itertext()).strip()
            ]
            body_parts = [
                "".join(node.itertext()).strip()
                for node in article.findall(".//body//p")
                if "".join(node.itertext()).strip()
            ]
            text = "\n\n".join(part for part in [title, "\n".join(abstract_parts), "\n".join(body_parts)] if part)
            if not text:
                continue
            if not pmcid:
                pmcid = _stable_id("pmc", text)
            documents.append(
                CaseDocument(
                    doc_id=f"pmc:{pmcid}",
                    source="pmc",
                    label=label,
                    title=title or None,
                    text=text,
                    abstract="\n".join(abstract_parts) or None,
                    source_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                    metadata={"pmcid": pmcid, "query_label": label},
                )
            )
        time.sleep(0.34)
        return documents

    def fetch_query(self, query: str, label: str, retmax: int = 10) -> list[CaseDocument]:
        return self.fetch(self.search(query, retmax=retmax), label=label)


class ClinicalTrialsClient(BaseClient):
    """Fetch neuro-oncology trial records from the ClinicalTrials.gov v2 API."""

    def fetch_query(self, query: str, label: str, page_size: int = 25) -> list[CaseDocument]:
        params = {
            "query.term": query,
            "pageSize": page_size,
            "format": "json",
        }
        payload = self._get(CLINICAL_TRIALS_URL, params=params).json()
        studies = payload.get("studies", [])
        documents: list[CaseDocument] = []
        for study in studies:
            protocol = study.get("protocolSection", {})
            identification = protocol.get("identificationModule", {})
            description = protocol.get("descriptionModule", {})
            eligibility = protocol.get("eligibilityModule", {})
            conditions = protocol.get("conditionsModule", {})
            nct_id = identification.get("nctId") or _stable_id("trial", str(study))
            title = identification.get("officialTitle") or identification.get("briefTitle") or "Clinical trial"
            parts = [
                title,
                description.get("briefSummary"),
                description.get("detailedDescription"),
                "Conditions: " + ", ".join(conditions.get("conditions", []) or []),
                eligibility.get("eligibilityCriteria"),
            ]
            text = "\n\n".join(part for part in parts if part)
            documents.append(
                CaseDocument(
                    doc_id=f"trial:{nct_id}",
                    source="clinicaltrials",
                    label=label,
                    title=title,
                    text=text,
                    source_url=f"https://clinicaltrials.gov/study/{nct_id}",
                    metadata={"nct_id": nct_id, "query_label": label},
                )
            )
        return documents


class MedPixClient(BaseClient):
    """Best-effort MedPix HTML collector for case-style educational text."""

    def search_case_links(self, query: str, retmax: int = 10) -> list[str]:
        html = self._get(MEDPIX_SEARCH_URL, params={"query": query}).text
        soup = BeautifulSoup(html, "html.parser")
        links: list[str] = []
        for anchor in soup.find_all("a", href=True):
            href = anchor["href"]
            if "/case" not in href:
                continue
            links.append(href if href.startswith("http") else f"https://medpix.nlm.nih.gov{href}")
        deduped: list[str] = []
        for link in links:
            if link not in deduped:
                deduped.append(link)
        return deduped[:retmax]

    def fetch_case(self, url: str, label: str) -> CaseDocument | None:
        html = self._get(url).text
        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else "MedPix case"
        sections = [node.get_text(" ", strip=True) for node in soup.find_all(["h1", "h2", "h3", "p", "li"])]
        text = "\n".join(chunk for chunk in sections if chunk)
        if not text:
            return None
        case_id = url.split("id=")[-1] if "id=" in url else _stable_id("medpix", url)
        return CaseDocument(
            doc_id=f"medpix:{case_id}",
            source="medpix",
            label=label,
            title=title,
            text=text,
            source_url=url,
            metadata={"query_label": label},
        )

    def fetch_query(self, query: str, label: str, retmax: int = 10) -> list[CaseDocument]:
        documents: list[CaseDocument] = []
        for link in self.search_case_links(query, retmax=retmax):
            case = self.fetch_case(link, label=label)
            if case is not None:
                documents.append(case)
        return documents
