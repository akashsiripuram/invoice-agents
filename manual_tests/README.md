# Manual test invoices

Seven invoices to try yourself in the app. Each one shows a different thing
the agents can do. All vendors are made up.

## How to test

1. Start the app: `.\.venv\Scripts\streamlit run app.py`
2. In the sidebar, click **Clear processed history** (so earlier runs don't count as duplicates).
3. Pick **Upload your own**, upload a file, click **Run agents**.
4. **Upload them in order 01 → 07**, then upload **01 again**. Some results depend on
   the vendor's history (07 compares prices with 01).
5. After all of them, look at the **Outbox**, **Payments** and **History** tabs.

## What you should see

| # | File | What it tests | Expected result |
|---|------|---------------|-----------------|
| 01 | `01_ganesh_hardware.pdf` (scanned PDF) | A clean invoice from a new vendor | ✅ **Passed** · 💸 Queued for payment on 2026-12-26 · note: first payment, check bank details · GST credit eligible |
| 02 | `02_technova_repair.png` (photo) | A hidden math error: RAM line says 2 × 2,650 = **5,800** (should be 5,300) | ❌ **Failed** · `LINE_MATH` · ✉️ email drafted to accounts@technova.example asking for a corrected invoice |
| 03 | `03_sai_transport.txt` | A GSTIN with a wrong last character (typo or fake) | ❌ **Failed** · `GSTIN_CHECKSUM` · ✉️ email to vendor (no address on the bill, so you type it in) |
| 04 | `04_mehta_uniforms.txt` | GST charged, but the vendor has no GSTIN | ❌ **Failed** · `TAX_WITHOUT_GSTIN` · GST credit blocked · ✉️ email to mehtatailors@mail.example |
| 05 | `05_orbit_furniture.pdf` (scanned PDF) | A correct but very large bill: ₹1,65,672 | ⚠️ **Needs review** · `LARGE_AMOUNT` · 👤 escalated to an approver, nothing sent to the vendor |
| 06 | `06_spice_route_catering.txt` | Food bill with GST | ✅ **Passed** · Food & Catering · **GST credit blocked** (Section 17(5)) · 💸 queued for payment |
| 07 | `07_ganesh_hardware_price_hike.txt` | Same vendor as 01, but LED bulbs went from ₹95 to **₹115** | ⚠️ **Needs review** · `PRICE_INCREASE` (+21%) · category reused from vendor history · ✉️ email asking the vendor to confirm the price |
| 01 again | `01_ganesh_hardware.pdf` | The same bill sent twice | ❌ **Failed** · `DUPLICATE` · ⛔ rejected, duplicate notice drafted |

At the end: **Payments** shows 01 and 06 (₹32,611 total), the **Outbox**
has the emails and notes, and **History** shows all 8 runs.

## Things to try

- Turn **Use LLM after extraction** off and run 02 again (after clearing history):
  the email is written from a template instead of by Gemini. Compare the two.
- Edit an email draft in the app, then click **Open in email app**.
- Make your own: open a `.txt` file, change a number so the math is wrong, upload it.
