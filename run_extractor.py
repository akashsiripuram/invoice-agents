"""Run the Extractor agent on invoice files and save the results as JSON.

Usage:
    python run_extractor.py                      # every file in samples/
    python run_extractor.py path/to/invoice.pdf  # one or more specific files
"""

import sys
from pathlib import Path

from agents.extractor import extract_invoice
from llm import LLMAuthError, LLMConnectionError, LLMError, LLMRateLimitError

SUPPORTED = {".pdf", ".txt", ".png", ".jpg", ".jpeg", ".webp", ".gif"}
OUTPUT_DIR = Path("output")


def main() -> None:
    if len(sys.argv) > 1:
        files = [Path(arg) for arg in sys.argv[1:]]
    else:
        files = sorted(p for p in Path("samples").iterdir() if p.suffix.lower() in SUPPORTED)

    OUTPUT_DIR.mkdir(exist_ok=True)

    for path in files:
        print(f"\n=== {path.name} ===")
        try:
            invoice = extract_invoice(path)
        except (LLMAuthError, LLMRateLimitError, LLMConnectionError) as e:
            sys.exit(str(e))  # these affect every file, so stop
        except LLMError as e:
            print(f"  FAILED: {e}")
            continue

        print(f"  Vendor : {invoice.vendor_name}")
        print(f"  Number : {invoice.invoice_number}   Date: {invoice.invoice_date}")
        print(f"  Items  : {len(invoice.line_items)}")
        print(f"  Total  : {invoice.currency} {invoice.total:,.2f}")
        if invoice.notes:
            print(f"  Notes  : {invoice.notes}")

        out_file = OUTPUT_DIR / f"{path.stem}.json"
        out_file.write_text(invoice.model_dump_json(indent=2), encoding="utf-8")
        print(f"  Saved  -> {out_file}")


if __name__ == "__main__":
    main()
