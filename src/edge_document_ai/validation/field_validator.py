
import re
from datetime import datetime


class FieldValidator:

    @staticmethod
    def validate_pan(value: str) -> bool:
        if not isinstance(value, str):
            return False

        return bool(
            re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", value.strip().upper())
        )

    @staticmethod
    def validate_aadhaar(value: str) -> bool:
        if not isinstance(value, str):
            return False

        normalized = value.replace(" ", "")

        return bool(re.fullmatch(r"\d{12}", normalized))

    @staticmethod
    def validate_date_of_birth(value: str) -> bool:
        if not isinstance(value, str):
            return False

        formats = [
            "%d-%m-%Y",
            "%d/%m/%Y",
            "%Y-%m-%d",
            "%d.%m.%Y"
        ]

        for date_format in formats:
            try:
                datetime.strptime(value.strip(), date_format)
                return True
            except ValueError:
                continue

        return False
