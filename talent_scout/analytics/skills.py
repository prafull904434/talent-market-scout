"""Skill canonicalisation and counting.

The tagging LLM is asked for canonical names, but batches tagged in parallel
still disagree ("Postgres" vs "PostgreSQL", "PowerBI" vs "Power BI"). Skills are
merged on a key built in three steps:

1. strip filler words ("advanced Excel skills" -> "excel"),
2. compact form that ignores case, spaces, dots, hyphens ("Power-BI" == "power bi"),
3. alias table for known variants ("postgres" -> PostgreSQL, "k8s" -> Kubernetes).

Each skill is counted at most once per posting. The same table doubles as a
keyword lexicon for the degraded mode used when the tagging LLM fails.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from ..schemas import PostingExtraction, SkillStat

# canonical display name -> surface forms seen in ads (lowercase)
ALIAS_GROUPS: dict[str, list[str]] = {
    "SQL": ["sql", "sql queries", "structured query language"],
    "PostgreSQL": ["postgresql", "postgres", "psql", "postgre sql"],
    "MySQL": ["mysql"],
    "SQL Server": ["sql server", "mssql", "ms sql", "microsoft sql server", "t-sql", "tsql"],
    "NoSQL": ["nosql"],
    "MongoDB": ["mongodb", "mongo db"],
    "Oracle": ["oracle", "oracle db", "pl/sql"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel", "spreadsheets"],
    "Power BI": ["power bi", "powerbi", "microsoft power bi", "power-bi"],
    "Tableau": ["tableau"],
    "Looker": ["looker"],
    "Looker Studio": ["looker studio", "google data studio", "data studio"],
    "Qlik": ["qlik", "qlikview", "qlik sense"],
    "Python": ["python", "python3"],
    "R": ["r", "r programming", "r language"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "SAS": ["sas"],
    "SPSS": ["spss", "ibm spss"],
    "Statistics": ["statistics", "statistical analysis", "statistical modelling", "statistical modeling"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "Generative AI": ["generative ai", "genai", "gen ai", "llms", "llm", "large language models"],
    "Data Visualisation": ["data visualisation", "data visualization", "dataviz", "data viz"],
    "Data Analysis": ["data analysis", "data analytics"],
    "Data Modelling": ["data modelling", "data modeling"],
    "Data Warehousing": ["data warehousing", "data warehouse"],
    "ETL": ["etl", "etl pipelines", "elt"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery", "google bigquery"],
    "Databricks": ["databricks"],
    "Spark": ["spark", "apache spark", "pyspark"],
    "Hadoop": ["hadoop"],
    "Airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt"],
    "Kafka": ["kafka", "apache kafka"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Google Cloud": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "CI/CD": ["ci/cd", "cicd", "ci cd", "continuous integration"],
    "Git": ["git"],
    "Linux": ["linux"],
    "Java": ["java", "core java"],
    "JavaScript": ["javascript", "js", "ecmascript"],
    "TypeScript": ["typescript"],
    "Node.js": ["node.js", "nodejs", "node js", "node"],
    "React": ["react", "reactjs", "react.js"],
    "Angular": ["angular", "angularjs"],
    "Vue.js": ["vue", "vue.js", "vuejs"],
    "HTML/CSS": ["html/css", "html", "css", "html5", "css3"],
    "C#": ["c#", "c sharp", "csharp"],
    "C++": ["c++", "cpp"],
    ".NET": [".net", "dotnet", ".net core"],
    "Go": ["go", "golang"],
    "Rust": ["rust"],
    "PHP": ["php"],
    "Ruby on Rails": ["ruby on rails", "rails", "ror"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "Spring Boot": ["spring boot", "springboot", "spring"],
    "Microservices": ["microservices", "microservice architecture", "microservices architecture"],
    "REST APIs": ["rest apis", "rest api", "restful apis", "restful", "rest"],
    "GraphQL": ["graphql"],
    "System Design": ["system design", "distributed systems"],
    "Agile": ["agile", "agile methodologies", "agile methodology"],
    "Scrum": ["scrum"],
    "JIRA": ["jira"],
    "Salesforce": ["salesforce", "sfdc"],
    "SAP": ["sap"],
    "AutoCAD": ["autocad", "auto cad", "autocadd"],
    "Civil 3D": ["civil 3d", "autocad civil 3d"],
    "Revit": ["revit", "autodesk revit"],
    "SolidWorks": ["solidworks", "solid works"],
    "CATIA": ["catia"],
    "Creo": ["creo", "ptc creo"],
    "ANSYS": ["ansys"],
    "MATLAB": ["matlab"],
    "GD&T": ["gd&t", "geometric dimensioning and tolerancing"],
    "PLC Programming": ["plc", "plc programming"],
    "HVAC": ["hvac"],
    "PE License": ["pe license", "professional engineer", "professional engineer license", "p.e. license"],
    "EIT/FE": ["eit", "engineer in training", "fe exam", "eit certification"],
    "Project Management": ["project management"],
    "PMP": ["pmp"],
    "Six Sigma": ["six sigma", "lean six sigma"],
    "Communication": [
        "communication", "communication skills", "verbal and written communication",
        "written and verbal communication", "excellent communication",
    ],
    "Stakeholder Management": ["stakeholder management", "stakeholder engagement"],
    "Problem Solving": ["problem solving", "problem-solving"],
    "A/B Testing": ["a/b testing", "ab testing", "experimentation"],
    "Google Analytics": ["google analytics", "ga4"],
    "Financial Modelling": ["financial modelling", "financial modeling"],
}

_FILLER_PREFIX = re.compile(
    r"^(?:advanced|basic|strong|excellent|good|solid|hands[- ]on|working|expert|proficient|proficiency in|"
    r"knowledge of|experience (?:with|in)|familiarity with)\s+",
    re.IGNORECASE,
)
_FILLER_SUFFIX = re.compile(r"\s+(?:skills?|experience|knowledge|proficiency|expertise)$", re.IGNORECASE)
_COMPACT_DROP = re.compile(r"[\s.\-_'’()]+")

# Surface forms too ambiguous to scan for in free text (fallback lexicon only).
_SCAN_EXCLUDE = {"r", "go", "rest", "spring", "node", "ml", "eit", "sap", "rails", "oracle", "react", "excel"}


def _compact(name: str) -> str:
    return _COMPACT_DROP.sub("", name.lower())


def _strip_filler(name: str) -> str:
    text = name.strip()
    for _ in range(2):
        text = _FILLER_PREFIX.sub("", text)
        text = _FILLER_SUFFIX.sub("", text)
    return text.strip()


_ALIAS_INDEX: dict[str, str] = {}
for _canonical, _forms in ALIAS_GROUPS.items():
    _ALIAS_INDEX[_compact(_canonical)] = _canonical
    for _form in _forms:
        _ALIAS_INDEX.setdefault(_compact(_form), _canonical)


def canonical_skill(name: str) -> tuple[str, str | None]:
    """Return (merge_key, canonical display or None if not in the alias table)."""
    cleaned = _strip_filler(name)
    key = _compact(cleaned)
    if key in _ALIAS_INDEX:
        canonical = _ALIAS_INDEX[key]
        return _compact(canonical), canonical
    return key, None


def count_skills(extractions: dict[str, PostingExtraction], posting_ids: list[str], top_n: int = 15) -> list[SkillStat]:
    """Most-requested skills across `posting_ids`, counted once per posting, variants merged."""
    postings_by_key: dict[str, list[str]] = defaultdict(list)
    surface_forms: dict[str, Counter] = defaultdict(Counter)
    canonical_names: dict[str, str] = {}
    for posting_id in posting_ids:
        tags = extractions.get(posting_id)
        if not tags:
            continue
        seen: set[str] = set()
        for raw in tags.skills:
            raw = raw.strip()
            if not raw or len(raw) > 60:
                continue
            key, canonical = canonical_skill(raw)
            if not key:
                continue
            surface_forms[key][raw] += 1
            if canonical:
                canonical_names[key] = canonical
            if key not in seen:
                seen.add(key)
                postings_by_key[key].append(posting_id)

    total = len(posting_ids) or 1
    stats = []
    for key, ids in postings_by_key.items():
        forms = surface_forms[key]
        display = canonical_names.get(key) or forms.most_common(1)[0][0]
        stats.append(
            SkillStat(
                skill=display,
                postings=len(ids),
                share=len(ids) / total,
                variants=sorted(forms),
                posting_ids=ids,
            )
        )
    stats.sort(key=lambda s: (-s.postings, s.skill.lower()))
    return stats[:top_n]


def _scan_pattern(form: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w+#]){re.escape(form)}(?![\w+#])", re.IGNORECASE)


_LEXICON: list[tuple[str, re.Pattern[str]]] = [
    (canonical, _scan_pattern(form))
    for canonical, forms in ALIAS_GROUPS.items()
    for form in {canonical.lower(), *forms}
    if form not in _SCAN_EXCLUDE and len(form) > 1
]
# Ambiguous in lower case ("excel at", "rest of"), reliable when capitalised as a proper noun.
_LEXICON += [
    (canonical, re.compile(rf"(?<![\w&]){re.escape(form)}(?![\w&'])"))
    for canonical, form in [
        ("Excel", "Excel"), ("R", "R"), ("SAP", "SAP"), ("Oracle", "Oracle"),
        ("React", "React"), ("REST APIs", "REST"), ("Node.js", "Node"),
    ]
]


def lexicon_skills(text: str) -> list[str]:
    """Degraded-mode skill extraction: canonical names whose surface forms appear in `text`."""
    found: list[str] = []
    for canonical, pattern in _LEXICON:
        if canonical not in found and pattern.search(text or ""):
            found.append(canonical)
    return found
