import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

from app.exceptions import DomainError

CSV_ALLOWED_EXTENSIONS = {".csv"}
CSV_ALLOWED_CONTENT_TYPES = {
    "text/csv",
    "application/csv",
    "application/vnd.ms-excel",
    "text/plain",
    "application/octet-stream",
}
CSV_REQUIRED_COLUMNS = frozenset({"row_id", "enquiry", "created_at"})
CSV_ALLOWED_COLUMNS = frozenset(
    {"row_id", "name", "email", "phone", "company", "enquiry", "created_at"}
)


@dataclass(frozen=True)
class CsvParsedRow:
    """Single parsed CSV data row ready for CsvRowAdapter normalization."""

    row_number: int
    raw_payload: dict[str, Any]
    row_id: str | None = None
    malformed_error: str | None = None


class CsvImportAdapter:
    """Validates uploaded CSV files and parses rows for row-by-row CsvRowAdapter ingestion."""

    def parse_bytes(
        self,
        *,
        filename: str,
        raw_bytes: bytes,
        content_type: str | None = None,
        max_bytes: int = 5 * 1024 * 1024,
        max_rows: int = 1000,
    ) -> list[CsvParsedRow]:
        """Validate CSV upload metadata/encoding/headers and extract ordered data rows."""
        clean_name = filename.strip() if filename else ""
        if not clean_name:
            raise DomainError(422, "INVALID_FILENAME", "CSV filename is required.")

        ext = Path(clean_name).suffix.lower()
        if ext not in CSV_ALLOWED_EXTENSIONS:
            raise DomainError(
                422,
                "UNSUPPORTED_FILE_TYPE",
                "Only .csv files are supported for CSV import.",
            )

        normalized_ct = content_type.split(";")[0].strip().lower() if content_type else None
        if normalized_ct and normalized_ct not in CSV_ALLOWED_CONTENT_TYPES:
            raise DomainError(
                422,
                "UNSUPPORTED_FILE_TYPE",
                f"Content-Type '{normalized_ct}' is not valid for a CSV upload.",
            )

        if len(raw_bytes) == 0:
            raise DomainError(422, "EMPTY_CSV_FILE", "Uploaded CSV file must not be empty.")

        if len(raw_bytes) > max_bytes:
            raise DomainError(
                422,
                "CSV_TOO_LARGE",
                f"CSV file exceeds maximum allowed size of {max_bytes} bytes.",
            )

        try:
            decoded = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DomainError(
                422,
                "INVALID_CSV_ENCODING",
                "CSV file must be valid UTF-8.",
            ) from exc

        if not decoded.strip():
            raise DomainError(422, "EMPTY_CSV_FILE", "Uploaded CSV file contains no content.")

        try:
            rows_iter = list(csv.reader(StringIO(decoded, newline="")))
        except csv.Error as exc:
            raise DomainError(
                422,
                "INVALID_CSV_FORMAT",
                "CSV file could not be parsed due to malformed syntax.",
            ) from exc

        if not rows_iter:
            raise DomainError(422, "EMPTY_CSV_FILE", "Uploaded CSV file has no header row.")

        raw_headers = rows_iter[0]
        headers = [col.strip() for col in raw_headers]
        if not headers or any(not col for col in headers):
            raise DomainError(
                422,
                "INVALID_CSV_HEADERS",
                "CSV header row must not contain empty column names.",
            )

        if len(set(headers)) != len(headers):
            raise DomainError(
                422,
                "INVALID_CSV_HEADERS",
                "CSV header row contains duplicate column names.",
            )

        header_set = set(headers)
        missing_required = sorted(CSV_REQUIRED_COLUMNS - header_set)
        if missing_required:
            raise DomainError(
                422,
                "INVALID_CSV_HEADERS",
                f"CSV file is missing required columns: {', '.join(missing_required)}.",
            )

        unexpected_cols = sorted(header_set - CSV_ALLOWED_COLUMNS)
        if unexpected_cols:
            raise DomainError(
                422,
                "INVALID_CSV_HEADERS",
                f"CSV file contains unexpected columns: {', '.join(unexpected_cols)}.",
            )

        row_id_idx = headers.index("row_id")
        parsed_rows: list[CsvParsedRow] = []
        data_row_num = 0

        for raw_row in rows_iter[1:]:
            # Ignore completely blank newline entries between or after rows.
            if not raw_row:
                continue

            data_row_num += 1
            if data_row_num > max_rows:
                raise DomainError(
                    422,
                    "CSV_TOO_MANY_ROWS",
                    f"CSV file exceeds maximum allowed limit of {max_rows} rows.",
                )

            raw_row_id: str | None = None
            if row_id_idx < len(raw_row):
                candidate = raw_row[row_id_idx].strip()
                raw_row_id = candidate if candidate else None

            if len(raw_row) != len(headers):
                parsed_rows.append(
                    CsvParsedRow(
                        row_number=data_row_num,
                        raw_payload={},
                        row_id=raw_row_id,
                        malformed_error=(
                            f"Expected {len(headers)} columns but found {len(raw_row)}."
                        ),
                    )
                )
                continue

            payload = dict(zip(headers, raw_row))
            parsed_rows.append(
                CsvParsedRow(
                    row_number=data_row_num,
                    raw_payload=payload,
                    row_id=raw_row_id,
                )
            )

        if not parsed_rows:
            raise DomainError(
                422,
                "EMPTY_CSV_FILE",
                "Uploaded CSV file contains headers only and no data rows.",
            )

        return parsed_rows
