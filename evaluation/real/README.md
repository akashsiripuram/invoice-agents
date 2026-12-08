# Real invoice evaluation

The generated test set (`evaluation/dataset`) checks that the pipeline works.
This folder checks how well it reads **real** bills: phone photos, scans,
handwriting, messy layouts.

## 1. Collect invoices

Put the files in `evaluation/real/files/`. Supported: `.pdf`, `.png`, `.jpg`,
`.jpeg`, `.webp`, `.txt`. Aim for 30 to 50, in a mix like this:

| Type | How many | Examples |
|------|----------|----------|
| Phone photos | 10 to 15 | Restaurant, shop or medical bills; angled, a bit blurry, poor light |
| Digital PDFs | 8 to 10 | Amazon / Flipkart tax invoices, electricity, broadband, Swiggy / Zomato |
| Scanned paper | 5 to 8 | Printed invoices that were scanned or photocopied |
| Handwritten | 3 to 5 | Local shop, carpenter or tailor bills |
| Unusual layouts | 3 to 5 | Multi-page, two columns, Hindi or Telugu text, stamps over numbers |

Include a few problems too: a bill with a real mistake (or a copy of a PDF where
you changed one amount), and two copies of the same bill.

**Privacy.** Gemini's free tier may use what you send to improve Google's models.
Crop or cover phone numbers, home addresses, account numbers and PAN first.
Your files and answers are kept out of git by default (see `.gitignore`); only
add them to the repo if you are happy for anyone to see them.

## 2. Write down the correct answers

Copy the template, then add one row per invoice:

```powershell
copy evaluation\real\answers_template.csv evaluation\real\answers.csv
```

Open `answers.csv` in Excel (or any spreadsheet) and fill it in. Rules:

| Column | What to write |
|--------|---------------|
| `file` | The file name in `files/`, e.g. `bill_01.jpg` (required) |
| `vendor_name` | Company name as printed |
| `vendor_gstin` | GSTIN as printed (spaces are fine) |
| `vendor_email` | Email if printed |
| `invoice_number` | As printed |
| `invoice_date`, `due_date` | **YYYY-MM-DD**, e.g. `2026-11-30` |
| `currency` | `INR`, `USD`, ... |
| `subtotal`, `tax_amount`, `total` | Numbers as printed; `1,250.00`, `₹1250` and `Rs 1250` all work. `tax_amount` = all GST added together |
| `line_items` | Optional. `description \| qty \| unit price \| amount`, items separated by `;` |
| `expected_errors` | Optional. Problems the Validator should flag, separated by `;` (e.g. `LINE_MATH`). Write `none` if the bill is correct |
| `notes` | Anything, for you (not scored) |

Two special values, because "I didn't fill this in" and "the bill doesn't have
it" are different:

- **Leave a cell empty** = don't score this field for this bill.
- **Write `-`** = the bill doesn't have it, so the right answer is "nothing"
  (e.g. no due date, no GSTIN on a handwritten bill).

Example rows:

```csv
file,vendor_name,vendor_gstin,vendor_email,invoice_number,invoice_date,due_date,currency,subtotal,tax_amount,total,line_items,expected_errors,notes
spice_garden.jpg,Spice Garden Restaurant,36AABCS1234Q1Z5,-,4521,2026-11-30,-,INR,"1,250.00",62.50,"1,312.50",Chicken Biryani | 2 | 450 | 900; Double Ka Meetha | 2 | 175 | 350,none,phone photo at night
kirana_handwritten.jpg,Sri Lakshmi Kirana,-,-,88,2026-12-02,-,INR,,,640,,none,handwritten; subtotal not written
online_order.pdf,Example Online Retail Pvt Ltd,29AAQCE4259Q1ZA,,IN-BLR7-1234,2026-11-14,-,INR,847.46,152.54,1000.00,,,
```

Valid `expected_errors` codes: `LINE_MATH`, `SUBTOTAL_MISMATCH`, `TOTAL_MISMATCH`,
`NO_LINE_ITEMS`, `TAX_WITHOUT_GSTIN`, `UNUSUAL_TAX_RATE`, `GSTIN_FORMAT`,
`GSTIN_STATE`, `GSTIN_CHECKSUM`, `FUTURE_DATE`, `DUE_BEFORE_INVOICE`, `NEGATIVE_AMOUNT`.

## 3. Check the answer sheet (free, no LLM calls)

```powershell
python evaluation\run_eval.py --dataset real --check
```

It lists missing files, bad dates or numbers, and unknown error codes, so you
can fix them before spending free-tier requests.

## 4. Run the evaluation

```powershell
python evaluation\run_eval.py --dataset real
```

The report goes to `evaluation/results/real/<provider>-<model>/REPORT.md` and
the app's **Accuracy** tab. Like the generated set, finished invoices are cached:
if the free-tier limit stops a run, run the same command later to continue.
Add more invoices any time; only the new ones are sent to Gemini.
