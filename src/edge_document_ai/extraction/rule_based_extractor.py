

import re

from edge_document_ai.core.interfaces import InformationExtractor


class RuleBasedExtractor(InformationExtractor):

    def _normalize_numeric_text(self, text):
        return (
            text.upper()
            .replace("O", "0")
            .replace("Q", "0")
            .replace("I", "1")
            .replace("L", "1")
            .replace("|", "1")
        )

    def _extract_label(self, text, labels, stop_labels=None):
        normalized_text = re.sub(r"[ \t]+", " ", text)
        label_pattern = "|".join(labels)

        if stop_labels:
            stop_pattern = "|".join(stop_labels)
            ending = rf"(?=[\s/]+(?:{stop_pattern})\b|$)"
        else:
            ending = r"$"

        pattern = (
            rf"(?:^|[\s/])(?:{label_pattern})"
            rf"\s*[:\-]?\s*(.*?)"
            rf"{ending}"
        )

        match = re.search(
            pattern,
            normalized_text,
            re.IGNORECASE | re.DOTALL
        )

        if not match:
            return None

        value = match.group(1).strip(" /:-")
        value = re.sub(
            r"^(?:(?:QT|HR)\s+)+",
            "",
            value,
            flags=re.IGNORECASE
        )

        return value.strip() or None

    def _extract_aadhaar_number(self, text):
        normalized = self._normalize_numeric_text(text)

        match = re.search(
            r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)",
            normalized
        )

        return match.group(0) if match else None

    def _extract_pan_number(self, text):
        normalized = text.upper()

        match = re.search(
            r"(?<![A-Z0-9])[A-Z]{5}[0-9OQIL|]{4}[A-Z](?![A-Z0-9])",
            normalized
        )

        if not match:
            return None

        value = match.group(0)

        return (
            value[:5]
            + value[5:9]
            .replace("O", "0")
            .replace("Q", "0")
            .replace("I", "1")
            .replace("L", "1")
            .replace("|", "1")
            + value[9]
        )

    def _extract_aadhaar_gender(self, text):
        match = re.search(
            r"\b(?:Gender|Sex)\s*[:\-]?\s*(Male|Female|Other)\b",
            text,
            re.IGNORECASE
        )

        return match.group(1).capitalize() if match else None

    def _extract_aadhaar_name(self, text):
        dob_pattern = (
            r"\b(?:Date\s+of\s+Birth|D\.?\s*O\.?\s*B\.?|"
            r"Birth\s+Date|Year\s+of\s+Birth)\b"
        )

        dob_match = re.search(dob_pattern, text, re.IGNORECASE)

        if not dob_match:
            return None

        preceding_text = text[:dob_match.start()].rstrip(" /")
        preceding_text = preceding_text.rsplit("/", 1)[-1].strip()
        preceding_text = re.sub(r"\s+", " ", preceding_text)

        candidate = preceding_text.split()

        if not 2 <= len(candidate) <= 4:
            return None

        if not all(
            re.fullmatch(r"[A-Za-z][A-Za-z'.-]*", word)
            for word in candidate
        ):
            return None

        return " ".join(candidate)

    def _is_name_candidate(self, text):
        words = text.strip().split()

        if not 2 <= len(words) <= 4:
            return False

        return all(
            re.fullmatch(r"[A-Za-z][A-Za-z'.-]*", word)
            for word in words
        )

    def _extract_aadhaar_name_from_regions(self, regions):
        dob_pattern = re.compile(
            r"\b(?:Date\s+of\s+Birth|D\.?\s*O\.?\s*B\.?|"
            r"Birth\s+Date|Year\s+of\s+Birth)\b",
            re.IGNORECASE
        )

        dob_regions = [
            region
            for region in regions
            if dob_pattern.search(region.text)
            and region.bounding_box is not None
        ]

        if len(dob_regions) != 1:
            return None

        dob_region = dob_regions[0]
        dob_x, dob_y, _, _ = dob_region.bounding_box

        candidates = []

        for region in regions:
            if region is dob_region:
                continue

            if region.page_number != dob_region.page_number:
                continue

            if region.bounding_box is None:
                continue

            if region.confidence is None or region.confidence < 0.75:
                continue

            if not self._is_name_candidate(region.text):
                continue

            candidate_x, candidate_y, _, candidate_height = (
                region.bounding_box
            )

            vertical_gap = dob_y - (
                candidate_y + candidate_height
            )

            horizontal_difference = abs(candidate_x - dob_x)

            if not 0 <= vertical_gap <= 0.12:
                continue

            if horizontal_difference > 0.06:
                continue

            candidates.append((vertical_gap, region.text.strip()))

        if len(candidates) != 1:
            return None

        return candidates[0][1]

    def _extract_aadhaar_father_name_from_regions(self, regions):
        candidates = []

        for region in regions:
            if region.bounding_box is None:
                continue

            if region.confidence is None or region.confidence < 0.75:
                continue

            match = re.search(
                r"\bS/O\s*[:\-]?\s*(.+)",
                region.text,
                re.IGNORECASE
            )

            if match:
                candidates.append(
                    (region, match.group(1).strip())
                )

        if len(candidates) != 1:
            return None, None

        return candidates[0]

    def _extract_aadhaar_address_from_regions(
        self,
        regions,
        father_region
    ):
        if father_region is None or father_region.bounding_box is None:
            return None

        father_x, father_y, _, father_height = (
            father_region.bounding_box
        )

        father_bottom = father_y + father_height
        address_lines = []

        candidates = sorted(
            [
                region
                for region in regions
                if region is not father_region
                and region.page_number == father_region.page_number
                and region.bounding_box is not None
                and region.confidence is not None
                and region.confidence >= 0.75
            ],
            key=lambda region: region.bounding_box[1]
        )

        for region in candidates:
            x, y, _, height = region.bounding_box
            value = region.text.strip()

            if y <= father_bottom:
                continue

            if y - father_bottom > 0.20:
                break

            if abs(x - father_x) > 0.08:
                continue

            if re.search(r"\d{4}\s?\d{4}\s?\d{4}", value):
                break

            if not value or self._is_name_candidate(value):
                continue

            address_lines.append(value)
            father_bottom = y + height

        return ", ".join(address_lines) if address_lines else None

    def _extract_pan_field_from_regions(
        self,
        regions,
        label_pattern,
        stop_label_patterns
    ):
        label_regex = re.compile(label_pattern, re.IGNORECASE)
        stop_regexes = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in stop_label_patterns
        ]

        label_regions = [
            region
            for region in regions
            if region.bounding_box is not None
            and region.confidence is not None
            and region.confidence >= 0.70
            and label_regex.fullmatch(region.text.strip())
        ]

        if len(label_regions) != 1:
            return None

        label_region = label_regions[0]
        label_x, label_y, _, label_height = label_region.bounding_box
        label_bottom = label_y + label_height

        stop_positions = []

        for region in regions:
            if region is label_region:
                continue

            if region.page_number != label_region.page_number:
                continue

            if region.bounding_box is None:
                continue

            if region.bounding_box[1] <= label_bottom:
                continue

            if any(
                pattern.search(region.text.strip())
                for pattern in stop_regexes
            ):
                stop_positions.append(region.bounding_box[1])

        next_label_y = min(stop_positions) if stop_positions else float("inf")

        candidates = []

        for region in regions:
            if region is label_region:
                continue

            if region.page_number != label_region.page_number:
                continue

            if region.bounding_box is None:
                continue

            if region.confidence is None or region.confidence < 0.75:
                continue

            candidate_x, candidate_y, _, candidate_height = (
                region.bounding_box
            )

            if candidate_y <= label_bottom:
                continue

            if candidate_y >= next_label_y:
                continue

            vertical_gap = candidate_y - label_bottom

            if vertical_gap > 0.12:
                continue

            if abs(candidate_x - label_x) > 0.06:
                continue

            if not self._is_name_candidate(region.text):
                continue

            candidates.append(
                (vertical_gap, region.text.strip())
            )

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def extract_with_regions(
        self,
        text: str,
        document_type: str,
        regions: list
    ) -> dict:
        result = self.extract(text, document_type)
        document_type = document_type.strip().casefold()

        if document_type == "pan":
            name = self._extract_pan_field_from_regions(
                regions,
                r"/?\s*(?:Full\s+)?Name",
                [
                    r"/?\s*Father'?s?\s+Name",
                    r"/?\s*Date\s+of\s+Birth",
                    r"/?\s*D\.?\s*O\.?\s*B\.?",
                    r"/?\s*Birth\s+Date"
                ]
            )

            father_name = self._extract_pan_field_from_regions(
                regions,
                r"/?\s*Father'?s?\s+Name",
                [
                    r"/?\s*Date\s+of\s+Birth",
                    r"/?\s*D\.?\s*O\.?\s*B\.?",
                    r"/?\s*Birth\s+Date"
                ]
            )

            if name:
                result["name"] = name

            if father_name:
                result["father_name"] = father_name

            return result

        if document_type != "aadhaar":
            return result

        if not result.get("name"):
            result["name"] = (
                self._extract_aadhaar_name_from_regions(regions)
            )

        father_region, father_name = (
            self._extract_aadhaar_father_name_from_regions(regions)
        )

        if father_name:
            result["father_name"] = father_name

        address = self._extract_aadhaar_address_from_regions(
            regions,
            father_region
        )

        if address:
            result["address"] = address

        return result

    def extract(self, text: str, document_type: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must be non-empty")

        if not isinstance(document_type, str) or not document_type.strip():
            raise ValueError("Document type must be non-empty")

        document_type = document_type.strip().casefold()

        if document_type == "aadhaar":
            return {
                "aadhaar_number": self._extract_aadhaar_number(text),
                "name": self._extract_label(
                    text,
                    [r"Name", r"Full Name"],
                    [
                        r"Date\s+of\s+Birth",
                        r"D\.?\s*O\.?\s*B\.?",
                        r"Birth\s+Date",
                        r"Year\s+of\s+Birth",
                        r"Gender",
                        r"Sex",
                        r"Father'?s?\s+Name",
                        r"Address"
                    ]
                ) or self._extract_aadhaar_name(text),
                "date_of_birth": self._extract_label(
                    text,
                    [
                        r"Date\s+of\s+Birth",
                        r"D\.?\s*O\.?\s*B\.?",
                        r"Birth\s+Date",
                        r"Year\s+of\s+Birth"
                    ],
                    [r"Gender", r"Sex", r"Address"]
                ),
                "gender": self._extract_aadhaar_gender(text),
                "father_name": self._extract_label(
                    text,
                    [
                        r"Father'?s?\s+Name",
                        r"Father\s+Name",
                        r"S/O"
                    ],
                    [
                        r"Date\s+of\s+Birth",
                        r"D\.?\s*O\.?\s*B\.?",
                        r"Address"
                    ]
                ),
                "address": self._extract_label(
                    text,
                    [r"Address", r"Residential\s+Address"]
                )
            }

        if document_type == "pan":
            return {
                "pan_number": self._extract_pan_number(text),
                "name": self._extract_label(
                    text,
                    [r"Name", r"Full Name"],
                    [
                        r"Father'?s?\s+Name",
                        r"Father\s+Name",
                        r"Date\s+of\s+Birth",
                        r"D\.?\s*O\.?\s*B\.?",
                        r"Birth\s+Date"
                    ]
                ),
                "father_name": self._extract_label(
                    text,
                    [
                        r"Father'?s?\s+Name",
                        r"Father\s+Name"
                    ],
                    [
                        r"Date\s+of\s+Birth",
                        r"D\.?\s*O\.?\s*B\.?",
                        r"Birth\s+Date"
                    ]
                ),
                "date_of_birth": self._extract_label(
                    text,
                    [
                        r"Date\s+of\s+Birth",
                        r"D\.?\s*O\.?\s*B\.?",
                        r"Birth\s+Date"
                    ]
                )
            }

        raise ValueError(
            f"Unsupported document type: {document_type}"
        )
