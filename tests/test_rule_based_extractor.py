from edge_document_ai.schemas.document import OCRRegion

from edge_document_ai.extraction.rule_based_extractor import RuleBasedExtractor


def test_aadhaar_extraction():
    extractor = RuleBasedExtractor()

    text = """
    GOVERNMENT OF INDIA
    Name: Rahul Kumar
    Date of Birth: 15-08-1994
    Gender: Male
    Aadhaar Number: 0000 1111 2222
    Father's Name: Suresh Kumar
    Address: 123 Civil Lines, Lucknow
    """

    result = extractor.extract(text, "aadhaar")

    assert result["name"] == "Rahul Kumar"
    assert result["date_of_birth"] == "15-08-1994"
    assert result["gender"] == "Male"
    assert result["aadhaar_number"] == "0000 1111 2222"
    assert result["father_name"] == "Suresh Kumar"
    assert result["address"] == "123 Civil Lines, Lucknow"


def test_pan_extraction():
    extractor = RuleBasedExtractor()

    text = """
    INCOME TAX DEPARTMENT
    Permanent Account Number: ABCDE1234F
    Name: Rahul Kumar
    Father's Name: Suresh Kumar
    Date of Birth: 15/08/1994
    """

    result = extractor.extract(text, "pan")

    assert result["pan_number"] == "ABCDE1234F"
    assert result["name"] == "Rahul Kumar"
    assert result["father_name"] == "Suresh Kumar"
    assert result["date_of_birth"] == "15/08/1994"


def test_missing_fields_return_none():
    extractor = RuleBasedExtractor()

    result = extractor.extract(
        "GOVERNMENT OF INDIA",
        "aadhaar"
    )

    assert result["aadhaar_number"] is None
    assert result["name"] is None


def test_unsupported_document_type():
    extractor = RuleBasedExtractor()

    try:
        extractor.extract("Sample text", "passport")
        assert False
    except ValueError:
        assert True


def test_aadhaar_with_ocr_digit_errors():
    extractor = RuleBasedExtractor()

    result = extractor.extract(
        "Aadhaar Number: OOOO 1111 2222",
        "aadhaar"
    )

    assert result["aadhaar_number"] == "0000 1111 2222"


def test_pan_with_ocr_digit_errors():
    extractor = RuleBasedExtractor()

    result = extractor.extract(
        "PAN: ABCDEO234F",
        "pan"
    )

    assert result["pan_number"] == "ABCDE0234F"


def test_dob_label_variations():
    extractor = RuleBasedExtractor()

    result = extractor.extract(
        "D.O.B: 15/08/1994",
        "pan"
    )

    assert result["date_of_birth"] == "15/08/1994"


def test_field_value_on_next_line():
    extractor = RuleBasedExtractor()

    result = extractor.extract(
        "Name:\nRahul Kumar\nDOB:\n15/08/1994",
        "pan"
    )

    assert result["name"] == "Rahul Kumar"
    assert result["date_of_birth"] == "15/08/1994"


def test_gender_label_variation():
    extractor = RuleBasedExtractor()

    result = extractor.extract(
        "Sex: Male",
        "aadhaar"
    )

    assert result["gender"] == "Male"

def test_aadhaar_gender_stops_before_following_number():
    extractor = RuleBasedExtractor()

    text = "Gender: Male 123456789012"

    result = extractor._extract_aadhaar_gender(text)

    assert result == "Male"


def test_aadhaar_gender_returns_none_when_missing():
    extractor = RuleBasedExtractor()

    text = "123456789012 15/08/1994"

    result = extractor._extract_aadhaar_gender(text)

    assert result is None


def test_aadhaar_name_fallback_before_dob():
    extractor = RuleBasedExtractor()

    text = "Gender: Male 123456789012 / RAHUL KUMAR / Date of Birth 15/08/1994"

    result = extractor._extract_aadhaar_name(text)

    assert result == "RAHUL KUMAR"


def test_aadhaar_name_fallback_returns_none_when_ambiguous():
    extractor = RuleBasedExtractor()

    text = "Gender: Male 123456789012 / 15/08/1994"

    result = extractor._extract_aadhaar_name(text)

    assert result is None


def test_labelled_aadhaar_name_takes_precedence():
    extractor = RuleBasedExtractor()

    text = "Name: RAHUL KUMAR / Date of Birth 15/08/1994"

    result = extractor.extract(text, "aadhaar")

    assert result["name"] == "RAHUL KUMAR"


def make_region(text, x, y, width, height, confidence=0.95, page=1):
    return OCRRegion(
        text=text,
        confidence=confidence,
        bounding_box=[x, y, width, height],
        page_number=page
    )


def test_aadhaar_name_region_fallback():
    extractor = RuleBasedExtractor()

    regions = [
        make_region("RAHUL KUMAR", 0.30, 0.40, 0.20, 0.03),
        make_region("Date of Birth", 0.31, 0.48, 0.20, 0.03)
    ]

    result = extractor.extract_with_regions(
        "Gender: Male 123456789012",
        "aadhaar",
        regions
    )

    assert result["name"] == "RAHUL KUMAR"


def test_aadhaar_name_region_rejects_misaligned_candidate():
    extractor = RuleBasedExtractor()

    regions = [
        make_region("RAHUL KUMAR", 0.60, 0.40, 0.20, 0.03),
        make_region("Date of Birth", 0.30, 0.48, 0.20, 0.03)
    ]

    result = extractor.extract_with_regions(
        "Gender: Male",
        "aadhaar",
        regions
    )

    assert result["name"] is None


def test_aadhaar_name_region_rejects_low_confidence():
    extractor = RuleBasedExtractor()

    regions = [
        make_region(
            "RAHUL KUMAR",
            0.30,
            0.40,
            0.20,
            0.03,
            confidence=0.60
        ),
        make_region("Date of Birth", 0.31, 0.48, 0.20, 0.03)
    ]

    result = extractor.extract_with_regions(
        "Gender: Male",
        "aadhaar",
        regions
    )

    assert result["name"] is None


def test_aadhaar_name_region_rejects_different_page():
    extractor = RuleBasedExtractor()

    regions = [
        make_region("RAHUL KUMAR", 0.30, 0.40, 0.20, 0.03, page=2),
        make_region("Date of Birth", 0.31, 0.48, 0.20, 0.03, page=1)
    ]

    result = extractor.extract_with_regions(
        "Gender: Male",
        "aadhaar",
        regions
    )

    assert result["name"] is None


def test_aadhaar_name_region_rejects_ambiguous_candidates():
    extractor = RuleBasedExtractor()

    regions = [
        make_region("RAHUL KUMAR", 0.30, 0.36, 0.20, 0.03),
        make_region("AMIT KUMAR", 0.31, 0.41, 0.20, 0.03),
        make_region("Date of Birth", 0.31, 0.48, 0.20, 0.03)
    ]

    result = extractor.extract_with_regions(
        "Gender: Male",
        "aadhaar",
        regions
    )

    assert result["name"] is None


def test_labelled_aadhaar_name_precedes_region_fallback():
    extractor = RuleBasedExtractor()

    regions = [
        make_region("AMIT KUMAR", 0.30, 0.40, 0.20, 0.03),
        make_region("Date of Birth", 0.31, 0.48, 0.20, 0.03)
    ]

    result = extractor.extract_with_regions(
        "Name: RAHUL KUMAR / Date of Birth 15/08/1994",
        "aadhaar",
        regions
    )

    assert result["name"] == "RAHUL KUMAR"
