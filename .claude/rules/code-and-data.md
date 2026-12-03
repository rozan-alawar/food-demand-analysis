---
paths:
  - "notebooks/**"
  - "**/*.py"
  - "**/*.ipynb"
  - "data/**"
---

# قاعدة: معايير الكود وسلامة البيانات

## 1. لا تعديل في `data/raw` أبدًا

- الملفات في `data/raw/` للقراءة فقط: لا كتابة، ولا حذف، ولا إعادة تسمية، ولا `to_csv` فوقها، ولا `mv` أو `sed -i` عليها.
- كل ناتج (بيانات منظّفة أو مدمجة) يُكتب في `data/processed/`.
- إذا بدا أن ملفًا خامًا يحتاج تصحيحًا، فصحّحه في الكود بعد القراءة، ووثّق ذلك في `docs/decisions.md`. لا تلمس الملف.

## 2. اطبع عدد الصفوف بعد كل ربط أو حذف

بعد كل `merge` أو `join` أو `concat` أو `drop` أو `dropna` أو `drop_duplicates` أو تصفية تُسقط صفوفًا:

```python
n_before = len(df)
df = df.merge(centers, on="center_id", how="left", validate="many_to_one")
print(f"merge centers: {n_before:,} → {len(df):,} rows")
assert len(df) == n_before          # في الربط many-to-one يجب ألا يتغير العدد
```

- استخدم `validate=` في كل `merge`.
- للحذف: اطبع عدد الصفوف المحذوفة ونسبتها من الإجمالي، واكتب سبب الحذف في `docs/decisions.md`.

## 3. معايير الكود

- Python 3 مع pandas وnumpy وscipy وstatsmodels وmatplotlib/seaborn فقط، من `requirements.txt`. شغّل الكود بـ `.venv/bin/python`.
- مسارات نسبية من جذر المستودع (`data/raw/train.csv`)، لا مسارات مطلقة.
- أسماء الأعمدة المشتقة بـ snake_case وبالإنجليزية، مثل `discount_pct` و`log_orders`، وتعريف كل عمود جديد في تعليق أو خلية Markdown.
- لا أرقام سحرية: الحدود والعتبات في متغيرات بأسماء واضحة (`OUTLIER_Z = 2.5`).
- الدوال تُكتب مرة واحدة وتُعاد. إذا تكرر منطق في notebookين فانقله إلى دالة.
- كل notebook:
  - مرقّم (`01_`، `02_`، ...).
  - يبدأ بخلية Markdown فيها السؤال الذي يجيب عنه، وينتهي بخلية الخلاصة.
  - يعمل من البداية للنهاية (Restart & Run All) قبل أي commit.
- لا تعرض أكثر من `head()` من البيانات في المخرجات، لأن البيانات لا تُرفع إلى GitHub.
- للحسابات الإحصائية اتبع المهارتين `demand-kpis` و`promo-impact-test`. لا تخترع تعريفًا بديلًا لمؤشر معرّف فيهما.
