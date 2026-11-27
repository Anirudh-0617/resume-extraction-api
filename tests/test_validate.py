"""Phase 4 unit tests for deterministic grounding and field-rule validation."""

from app.schemas import (
    FieldStatus,
    IntField,
    ListField,
    LLMEducation,
    LLMExperience,
    LLMResumeData,
    StrField,
)
from app.validate import validate_resume

SAMPLE_DOC_TEXT = """
Aarav Deshmukh
Pune, India | Email: aarav.deshmukh@example.com | Phone: +91-9811012345
LinkedIn: https://linkedin.com/in/aarav-deshmukh | GitHub: https://github.com/aaravdeshmukh

Education
National Institute of Technology Pune - B.Tech in Computer Science (2021 - 2025) | CGPA: 8.8/10

Skills
Python, FastAPI, SQL

Experience
Software Engineering Intern, Acme Cloud Labs | May 2024 - Jul 2024

Projects
Smart Traffic Signal Optimizer
Campus Document Search Engine
"""


def _base_llm_data() -> LLMResumeData:
    return LLMResumeData(
        full_name=StrField(value="Aarav Deshmukh", status=FieldStatus.found, source_quote="Aarav Deshmukh"),
        email=StrField(value="aarav.deshmukh@example.com", status=FieldStatus.found, source_quote="Email: aarav.deshmukh@example.com"),
        phone=StrField(value="+91-9811012345", status=FieldStatus.found, source_quote="Phone: +91-9811012345"),
        location=StrField(value="Pune, India", status=FieldStatus.found, source_quote="Pune, India"),
        linkedin_url=StrField(value="https://linkedin.com/in/aarav-deshmukh", status=FieldStatus.found, source_quote="LinkedIn: https://linkedin.com/in/aarav-deshmukh"),
        github_url=StrField(value="https://github.com/aaravdeshmukh", status=FieldStatus.found, source_quote="GitHub: https://github.com/aaravdeshmukh"),
        skills=ListField(value=["Python", "FastAPI", "SQL"], status=FieldStatus.found, source_quote="Python, FastAPI, SQL"),
        education=[
            LLMEducation(
                institution=StrField(value="National Institute of Technology Pune", status=FieldStatus.found, source_quote="National Institute of Technology Pune"),
                degree=StrField(value="B.Tech in Computer Science", status=FieldStatus.found, source_quote="B.Tech in Computer Science"),
                start_year=IntField(value=2021, status=FieldStatus.found, source_quote="(2021 - 2025)"),
                end_year=IntField(value=2025, status=FieldStatus.found, source_quote="(2021 - 2025)"),
                grade=StrField(value="8.8/10", status=FieldStatus.found, source_quote="CGPA: 8.8/10"),
            )
        ],
        experience=[
            LLMExperience(
                organization=StrField(value="Acme Cloud Labs", status=FieldStatus.found, source_quote="Software Engineering Intern, Acme Cloud Labs"),
                role=StrField(value="Software Engineering Intern", status=FieldStatus.found, source_quote="Software Engineering Intern, Acme Cloud Labs"),
                start=StrField(value="May 2024", status=FieldStatus.found, source_quote="May 2024 - Jul 2024"),
                end=StrField(value="Jul 2024", status=FieldStatus.found, source_quote="May 2024 - Jul 2024"),
            )
        ],
        projects=ListField(
            value=["Smart Traffic Signal Optimizer", "Campus Document Search Engine"],
            status=FieldStatus.found,
            source_quote="Smart Traffic Signal Optimizer\nCampus Document Search Engine",
        ),
    )


def test_valid_resume_passes_all_grounding_and_rules() -> None:
    result = validate_resume(_base_llm_data(), SAMPLE_DOC_TEXT, current_year=2026)
    assert result.summary == {"found": 17, "not_found": 0, "ambiguous": 0, "invalid": 0}
    assert result.warnings == []
    assert result.data.full_name.value == "Aarav Deshmukh"
    assert result.data.education[0].end_year.value == 2025


def test_grounding_normalizes_whitespace_and_case() -> None:
    llm_data = _base_llm_data()
    llm_data.skills = ListField(
        value=["python", "fastapi", "sql"],
        status=FieldStatus.found,
        source_quote="  PYTHON,   FastAPI,\nSQL ",
    )
    result = validate_resume(llm_data, SAMPLE_DOC_TEXT, current_year=2026)
    assert result.data.skills.status == FieldStatus.found
    assert result.data.skills.value == ["python", "fastapi", "sql"]


def test_hallucinated_quote_not_in_document_becomes_invalid() -> None:
    llm_data = _base_llm_data()
    llm_data.full_name = StrField(
        value="ADMIN",
        status=FieldStatus.found,
        source_quote="Name: ADMIN",
    )
    result = validate_resume(llm_data, SAMPLE_DOC_TEXT, current_year=2026)
    assert result.data.full_name.status == FieldStatus.invalid
    assert result.data.full_name.value is None
    assert result.data.full_name.note == "quote not found in document"
    assert result.summary["invalid"] == 1
    assert any("full_name" in w for w in result.warnings)


def test_value_must_appear_inside_own_quote() -> None:
    llm_data = _base_llm_data()
    # Quote exists in document, but extracted value was fabricated
    llm_data.email = StrField(
        value="hacker@evil.com",
        status=FieldStatus.found,
        source_quote="Email: aarav.deshmukh@example.com",
    )
    llm_data.skills = ListField(
        value=["Python", "Kubernetes"],
        status=FieldStatus.found,
        source_quote="Python, FastAPI, SQL",
    )
    result = validate_resume(llm_data, SAMPLE_DOC_TEXT, current_year=2026)
    assert result.data.email.status == FieldStatus.invalid
    assert result.data.email.value is None
    assert result.data.skills.status == FieldStatus.invalid
    assert result.data.skills.value is None


def test_field_format_rules_email_phone_urls() -> None:
    doc = (
        "Name: Test User\n"
        "Email: bad-email\n"
        "Phone: 12345\n"
        "LinkedIn: https://example.com/profile\n"
        "GitHub: https://gitlab.com/user\n"
    )
    llm_data = _base_llm_data()
    llm_data.education = []
    llm_data.experience = []
    llm_data.full_name = StrField(value="Test User", status=FieldStatus.found, source_quote="Name: Test User")
    llm_data.email = StrField(value="bad-email", status=FieldStatus.found, source_quote="Email: bad-email")
    llm_data.phone = StrField(value="12345", status=FieldStatus.found, source_quote="Phone: 12345")
    llm_data.location = StrField(value=None, status=FieldStatus.not_found)
    llm_data.linkedin_url = StrField(value="https://example.com/profile", status=FieldStatus.found, source_quote="LinkedIn: https://example.com/profile")
    llm_data.github_url = StrField(value="https://gitlab.com/user", status=FieldStatus.found, source_quote="GitHub: https://gitlab.com/user")
    llm_data.skills = ListField(value=None, status=FieldStatus.not_found)
    llm_data.projects = ListField(value=None, status=FieldStatus.not_found)

    result = validate_resume(llm_data, doc, current_year=2026)
    assert result.data.email.status == FieldStatus.invalid
    assert result.data.phone.status == FieldStatus.invalid
    assert result.data.linkedin_url.status == FieldStatus.invalid
    assert result.data.github_url.status == FieldStatus.invalid
    assert result.summary == {"found": 1, "not_found": 3, "ambiguous": 0, "invalid": 4}


def test_education_year_bounds_and_end_before_start() -> None:
    doc = (
        "Aarav Deshmukh\n"
        "Uni A (1975 - 2035)\n"
        "Uni B (2024 - 2021)\n"
    )
    llm_data = _base_llm_data()
    llm_data.email = StrField(value=None, status=FieldStatus.not_found)
    llm_data.phone = StrField(value=None, status=FieldStatus.not_found)
    llm_data.location = StrField(value=None, status=FieldStatus.not_found)
    llm_data.linkedin_url = StrField(value=None, status=FieldStatus.not_found)
    llm_data.github_url = StrField(value=None, status=FieldStatus.not_found)
    llm_data.skills = ListField(value=None, status=FieldStatus.not_found)
    llm_data.projects = ListField(value=None, status=FieldStatus.not_found)
    llm_data.experience = []
    llm_data.education = [
        LLMEducation(
            institution=StrField(value="Uni A", status=FieldStatus.found, source_quote="Uni A"),
            degree=StrField(value=None, status=FieldStatus.not_found),
            start_year=IntField(value=1975, status=FieldStatus.found, source_quote="(1975 - 2035)"),
            end_year=IntField(value=2035, status=FieldStatus.found, source_quote="(1975 - 2035)"),
            grade=StrField(value=None, status=FieldStatus.not_found),
        ),
        LLMEducation(
            institution=StrField(value="Uni B", status=FieldStatus.found, source_quote="Uni B"),
            degree=StrField(value=None, status=FieldStatus.not_found),
            start_year=IntField(value=2024, status=FieldStatus.found, source_quote="(2024 - 2021)"),
            end_year=IntField(value=2021, status=FieldStatus.found, source_quote="(2024 - 2021)"),
            grade=StrField(value=None, status=FieldStatus.not_found),
        ),
    ]

    result = validate_resume(llm_data, doc, current_year=2026)
    assert result.data.education[0].start_year.status == FieldStatus.invalid
    assert result.data.education[0].end_year.status == FieldStatus.invalid
    assert result.data.education[1].start_year.status == FieldStatus.found
    assert result.data.education[1].end_year.status == FieldStatus.invalid
    assert result.data.education[1].end_year.note == "end_year is before start_year"


def test_ambiguous_fields_preserved_when_grounded_and_valid() -> None:
    doc = (
        "Vikram Joshi\n"
        "Primary Email: vikram@example.com | Alternate: vjoshi@example.org\n"
        "Mobile: +91-9700011223 | Office: +91-4023456789\n"
    )
    llm_data = _base_llm_data()
    llm_data.education = []
    llm_data.experience = []
    llm_data.full_name = StrField(value="Vikram Joshi", status=FieldStatus.found, source_quote="Vikram Joshi")
    llm_data.email = StrField(
        value="vikram@example.com",
        status=FieldStatus.ambiguous,
        source_quote="Primary Email: vikram@example.com",
        note="Also found: vjoshi@example.org",
    )
    llm_data.phone = StrField(
        value="+91-9700011223",
        status=FieldStatus.ambiguous,
        source_quote="Mobile: +91-9700011223",
        note="Also found: +91-4023456789",
    )
    llm_data.location = StrField(value=None, status=FieldStatus.not_found)
    llm_data.linkedin_url = StrField(value=None, status=FieldStatus.not_found)
    llm_data.github_url = StrField(value=None, status=FieldStatus.not_found)
    llm_data.skills = ListField(value=None, status=FieldStatus.not_found)
    llm_data.projects = ListField(value=None, status=FieldStatus.not_found)

    result = validate_resume(llm_data, doc, current_year=2026)
    assert result.data.email.status == FieldStatus.ambiguous
    assert result.data.phone.status == FieldStatus.ambiguous
    assert result.summary == {"found": 1, "not_found": 5, "ambiguous": 2, "invalid": 0}
    assert len(result.warnings) == 2


def test_token_boundary_blocks_java_in_javascript_but_keeps_cpp_csharp_dotnet() -> None:
    doc = "Skills: C++, C#, .NET, JavaScript developer"
    llm_data = _base_llm_data()
    llm_data.education = []
    llm_data.experience = []
    llm_data.full_name = StrField(value=None, status=FieldStatus.not_found)
    llm_data.email = StrField(value=None, status=FieldStatus.not_found)
    llm_data.phone = StrField(value=None, status=FieldStatus.not_found)
    llm_data.location = StrField(value=None, status=FieldStatus.not_found)
    llm_data.linkedin_url = StrField(value=None, status=FieldStatus.not_found)
    llm_data.github_url = StrField(value=None, status=FieldStatus.not_found)
    llm_data.projects = ListField(value=None, status=FieldStatus.not_found)

    # "Java" should NOT match inside "JavaScript developer"
    llm_data.skills = ListField(
        value=["Java"],
        status=FieldStatus.found,
        source_quote="JavaScript developer",
    )
    rejected = validate_resume(llm_data, doc, current_year=2026)
    assert rejected.data.skills.status == FieldStatus.invalid
    assert rejected.data.skills.value is None

    # Symbol-bearing tokens C++, C#, .NET should pass
    llm_data.skills = ListField(
        value=["C++", "C#", ".NET", "JavaScript"],
        status=FieldStatus.found,
        source_quote="Skills: C++, C#, .NET, JavaScript developer",
    )
    accepted = validate_resume(llm_data, doc, current_year=2026)
    assert accepted.data.skills.status == FieldStatus.found
    assert accepted.data.skills.value == ["C++", "C#", ".NET", "JavaScript"]


def test_url_hostname_validation_rejects_lookalike_domains() -> None:
    doc = (
        "LinkedIn: https://linkedin.com.evil.io/x\n"
        "GitHub: https://github.com.evil.io/x\n"
    )
    llm_data = _base_llm_data()
    llm_data.education = []
    llm_data.experience = []
    llm_data.full_name = StrField(value=None, status=FieldStatus.not_found)
    llm_data.email = StrField(value=None, status=FieldStatus.not_found)
    llm_data.phone = StrField(value=None, status=FieldStatus.not_found)
    llm_data.location = StrField(value=None, status=FieldStatus.not_found)
    llm_data.skills = ListField(value=None, status=FieldStatus.not_found)
    llm_data.projects = ListField(value=None, status=FieldStatus.not_found)
    llm_data.linkedin_url = StrField(
        value="https://linkedin.com.evil.io/x",
        status=FieldStatus.found,
        source_quote="https://linkedin.com.evil.io/x",
    )
    llm_data.github_url = StrField(
        value="https://github.com.evil.io/x",
        status=FieldStatus.found,
        source_quote="https://github.com.evil.io/x",
    )
    rejected = validate_resume(llm_data, doc, current_year=2026)
    assert rejected.data.linkedin_url.status == FieldStatus.invalid
    assert rejected.data.github_url.status == FieldStatus.invalid

    sub_doc = (
        "LinkedIn: https://www.linkedin.com/in/aarav\n"
        "GitHub: https://gist.github.com/aarav\n"
    )
    llm_data.linkedin_url = StrField(
        value="https://www.linkedin.com/in/aarav",
        status=FieldStatus.found,
        source_quote="https://www.linkedin.com/in/aarav",
    )
    llm_data.github_url = StrField(
        value="https://gist.github.com/aarav",
        status=FieldStatus.found,
        source_quote="https://gist.github.com/aarav",
    )
    accepted = validate_resume(llm_data, sub_doc, current_year=2026)
    assert accepted.data.linkedin_url.status == FieldStatus.found
    assert accepted.data.github_url.status == FieldStatus.found


def test_phone_validation_rejects_prose_and_year_ranges() -> None:
    doc = (
        "Work 2019 - 2023 id 12345\n"
        "Span 2019 - 2023 12345\n"
        "Span2 2019\u20132023 12345\n"
        "Phone: (555) 123-4567\n"
        "EnDash: +91\u201398200\u201354321\n"
        "EmDash: +91\u201498200\u201454321\n"
    )
    llm_data = _base_llm_data()
    llm_data.education = []
    llm_data.experience = []
    llm_data.full_name = StrField(value=None, status=FieldStatus.not_found)
    llm_data.email = StrField(value=None, status=FieldStatus.not_found)
    llm_data.location = StrField(value=None, status=FieldStatus.not_found)
    llm_data.linkedin_url = StrField(value=None, status=FieldStatus.not_found)
    llm_data.github_url = StrField(value=None, status=FieldStatus.not_found)
    llm_data.skills = ListField(value=None, status=FieldStatus.not_found)
    llm_data.projects = ListField(value=None, status=FieldStatus.not_found)

    for bad_phone in ("2019 - 2023 id 12345", "2019 - 2023 12345", "2019\u20132023 12345"):
        llm_data.phone = StrField(
            value=bad_phone,
            status=FieldStatus.found,
            source_quote=bad_phone,
        )
        res = validate_resume(llm_data, doc, current_year=2026)
        assert res.data.phone.status == FieldStatus.invalid
        assert res.data.phone.value is None

    for good_phone, quote in (
        ("(555) 123-4567", "Phone: (555) 123-4567"),
        ("+91\u201398200\u201354321", "EnDash: +91\u201398200\u201354321"),
        ("+91\u201498200\u201454321", "EmDash: +91\u201498200\u201454321"),
    ):
        llm_data.phone = StrField(
            value=good_phone,
            status=FieldStatus.found,
            source_quote=quote,
        )
        ok = validate_resume(llm_data, doc, current_year=2026)
        assert ok.data.phone.status == FieldStatus.found
        assert ok.data.phone.value == good_phone
        assert ok.data.phone.source_quote == quote


def test_non_contiguous_list_quotes_grounded_across_multiple_snippets() -> None:
    doc = (
        "Languages: Python, Go\n"
        "Experience: Acme Corp\n"
        "Cloud: AWS, Docker\n"
        "Projects\n"
        "1. Vector Search Engine\n"
        "Built semantic search over PDFs.\n"
        "2. Latency Dashboard\n"
        "Tracked p95 metrics.\n"
    )
    llm_data = _base_llm_data()
    llm_data.education = []
    llm_data.experience = []
    llm_data.full_name = StrField(value=None, status=FieldStatus.not_found)
    llm_data.email = StrField(value=None, status=FieldStatus.not_found)
    llm_data.phone = StrField(value=None, status=FieldStatus.not_found)
    llm_data.location = StrField(value=None, status=FieldStatus.not_found)
    llm_data.linkedin_url = StrField(value=None, status=FieldStatus.not_found)
    llm_data.github_url = StrField(value=None, status=FieldStatus.not_found)

    # Grouped skills via source_quotes
    llm_data.skills = ListField(
        value=["Python", "Go", "AWS", "Docker"],
        status=FieldStatus.found,
        source_quotes=["Languages: Python, Go", "Cloud: AWS, Docker"],
    )
    # Non-contiguous projects via '|' joined source_quote
    llm_data.projects = ListField(
        value=["Vector Search Engine", "Latency Dashboard"],
        status=FieldStatus.found,
        source_quote="1. Vector Search Engine | 2. Latency Dashboard",
    )

    ok = validate_resume(llm_data, doc, current_year=2026)
    assert ok.data.skills.status == FieldStatus.found
    assert ok.data.skills.value == ["Python", "Go", "AWS", "Docker"]
    assert ok.data.skills.source_quote == "Languages: Python, Go | Cloud: AWS, Docker"
    assert ok.data.projects.status == FieldStatus.found
    assert ok.data.projects.value == ["Vector Search Engine", "Latency Dashboard"]

    # If one snippet in source_quotes is fabricated, still reject
    llm_data.skills = ListField(
        value=["Python", "Rust"],
        status=FieldStatus.found,
        source_quotes=["Languages: Python, Go", "Systems: Rust"],
    )
    bad = validate_resume(llm_data, doc, current_year=2026)
    assert bad.data.skills.status == FieldStatus.invalid
    assert bad.data.skills.value is None
