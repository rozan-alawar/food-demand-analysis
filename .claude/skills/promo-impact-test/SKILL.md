---
name: promo-impact-test
description: Measure and statistically test how much email promotions (emailer_for_promotion), homepage featuring (homepage_featured) and discounts (base_price vs checkout_price) change num_orders in the meal-delivery data. Use for analysis questions 4 and 5, or any request like "does the email/homepage/discount raise demand and by how much", "اختبر أثر العروض", "أثر الخصم على الطلب".
---

# promo-impact-test: اختبار أثر أدوات التسويق على الطلب

تجيب هذه المهارة عن سؤالين: **هل** ترفع أداة تسويقية الطلب، و**بكم** (بالنسبة المئوية، مع فترة ثقة). وتمنع الخطأ الأشهر في هذا المشروع: نسب كل الفرق إلى الأداة، بينما الشركة تروّج غالبًا لوجبات ومراكز طلبها مرتفع أصلًا.

## متى تُستخدم

- سؤال التحليل 4: البريد الترويجي والظهور في الصفحة الرئيسية.
- سؤال التحليل 5: علاقة الخصم بالطلب.
- أي توصية في التقرير تقول «استخدموا الأداة X أكثر».

## القاعدة الأساسية: سُلَّم التقدير من 3 درجات

احسب الأثر بالدرجات الثلاث **دائمًا**، واعرضها معًا في جدول واحد. الفرق بين الدرجات هو نفسه دليل على حجم التحيّز.

| الدرجة | المقارنة | ماذا تضبط | الاختبار |
| --- | --- | --- | --- |
| 1. ساذجة | كل الصفوف مع الأداة ضد كل الصفوف بدونها | لا شيء | Mann-Whitney U |
| 2. مزدوجة | الوجبة نفسها في المركز نفسه، مع الأداة وبدونها، والأداة الأخرى = 0 | الفروق الثابتة بين الوجبات والمراكز | Wilcoxon signed-rank على فروق الأزواج |
| 3. انحدار | `log(num_orders)` على الأدوات الثلاث معًا، مع تأثيرات ثابتة للزوج (مركز×وجبة) وللأسبوع | ما سبق + الأدوات الأخرى + موسمية الأسابيع | OLS بأخطاء معيارية مجمّعة حسب `center_id` |

**الرقم الذي يدخل التقرير هو رقم الدرجة 3.** الدرجتان 1 و2 للمقارنة فقط، ولإظهار أن الرقم الساذج مبالغ فيه.

## الخطوات

### 1. التجهيز

```python
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm

df = pd.read_csv("data/raw/train.csv")
df["log_orders"] = np.log(df["num_orders"])          # num_orders >= 1 دائمًا، فالـ log آمن
df["discount_pct"] = (df["base_price"] - df["checkout_price"]) / df["base_price"]
df["pair"] = df["center_id"].astype(str) + "_" + df["meal_id"].astype(str)

# الأداتان تتداخلان: اعرض هذا الجدول في الـ notebook قبل أي اختبار
print(pd.crosstab(df["emailer_for_promotion"], df["homepage_featured"]))
```

### 2. الدرجة 1: المقارنة الساذجة

```python
def naive(df, tool):
    on  = df.loc[df[tool] == 1, "num_orders"]
    off = df.loc[df[tool] == 0, "num_orders"]
    p = stats.mannwhitneyu(on, off, alternative="two-sided").pvalue
    return dict(tool=tool, n_on=len(on), n_off=len(off),
                median_on=on.median(), median_off=off.median(),
                lift_pct=(on.median() / off.median() - 1) * 100, p_value=p)
```

### 3. الدرجة 2: المقارنة المزدوجة داخل الزوج

```python
def paired(df, tool, other):
    sub = df[df[other] == 0]                                  # اعزل الأداة الأخرى
    g = sub.groupby(["pair", tool])["log_orders"].mean().unstack().dropna()
    d = g[1] - g[0]                                           # فرق log لكل زوج
    p = stats.wilcoxon(d).pvalue
    return dict(tool=tool, n_pairs=len(d),
                lift_pct=(np.exp(d.median()) - 1) * 100,      # الوسيط عبر الأزواج
                share_pairs_up=(d > 0).mean(), p_value=p)
```

`share_pairs_up` رقم سهل للعميل: «في X% من الحالات ارتفع طلب الوجبة نفسها في المركز نفسه عند استخدام الأداة».

### 4. الدرجة 3: الانحدار بتأثيرات ثابتة

البيانات فيها حوالي 3,600 زوج و145 أسبوعًا، فإضافتها كمتغيرات وهمية (dummies) بطيئة جدًا. استخدم الطرح المتكرر للمتوسطات (alternating projections). هذه الطريقة تعطي معاملات التأثيرات الثابتة الثنائية نفسها:

```python
def twoway_demean(df, cols, a="pair", b="week", n_iter=20):
    out = df[cols].astype(float).copy()
    for _ in range(n_iter):
        out = out - out.groupby(df[a]).transform("mean")
        out = out - out.groupby(df[b]).transform("mean")
    return out

X = ["emailer_for_promotion", "homepage_featured", "discount_pct"]
dm = twoway_demean(df, ["log_orders"] + X)
m = sm.OLS(dm["log_orders"], dm[X]).fit(cov_type="cluster",
                                        cov_kwds={"groups": df["center_id"]})
ci = m.conf_int()
res = pd.DataFrame({
    "effect_pct":  (np.exp(m.params) - 1) * 100,
    "ci_low_pct":  (np.exp(ci[0]) - 1) * 100,
    "ci_high_pct": (np.exp(ci[1]) - 1) * 100,
    "p_value": m.pvalues,
})
```

- معامل الأداة الثنائية b يعني: الطلب يتغير بنسبة `(e^b − 1) × 100%`.
- **الخصم:** لا تقرأ معامله «لكل 100% خصم». ترجمه إلى خطوة واقعية: `(e^(b × 0.10) − 1) × 100` = أثر زيادة الخصم 10 نقاط مئوية.

### 5. الخصم كفئات (للرسم وللعميل)

```python
bins   = [-np.inf, -1e-9, 0.05, 0.15, 0.30, np.inf]
labels = ["السعر أعلى من الأساسي", "0–5%", "5–15%", "15–30%", "أكثر من 30%"]
df["discount_band"] = pd.cut(df["discount_pct"], bins=bins, labels=labels)
df.groupby("discount_band", observed=True)["num_orders"].agg(["size", "median", "mean"])
```

حوالي ربع الصفوف فيها `checkout_price > base_price`، أي خصم سالب. أبقِها كفئة مستقلة ولا تحذفها، ووثّق ذلك في `docs/decisions.md`.

## شكل المخرجات

1. **جدول السُّلَّم:** صف لكل أداة، وأعمدة: ساذج %، مزدوج %، انحدار % [فترة الثقة]، عدد الأزواج، p.
2. **رسم واحد:** أعمدة أفقية لأثر الانحدار مع فترة الثقة لكل أداة، وحفظه في `reports/figures/q4_promo_effect.png`. العنوان يذكر الخلاصة، مثل «البريد الترويجي يرفع طلب الوجبة نفسها ~X%».
3. **رسم الخصم:** وسيط الطلب لكل فئة خصم، وحفظه في `reports/figures/q5_discount_bands.png`.
4. **فقرة للعميل** بهذه الصيغة:
   > **تثبته البيانات:** في الأسابيع التي أُرسل فيها بريد ترويجي، كان طلب الوجبة نفسها في المركز نفسه أعلى بحوالي X% (بين A% وB%)، بعد استبعاد أثر الصفحة الرئيسية والخصم والموسم.
   > **تفسير محتمل:** أن البريد هو سبب الزيادة. لم توزَّع العروض عشوائيًا، فقد يكون فريق التسويق اختار أسابيع كان الطلب سيرتفع فيها أصلًا.

## فحوصات إلزامية قبل اعتماد النتيجة

- [ ] الترتيب المتوقع هو: الساذج ≥ المزدوج ≥ الانحدار. إذا كان رقم الانحدار أكبر من الساذج فراجع الكود قبل أي تفسير.
- [ ] `n_pairs` مذكور. إذا كان أقل من 100 زوج فالنتيجة ضعيفة، وقل ذلك.
- [ ] فترة الثقة مذكورة، وليس قيمة p وحدها. مع 456 ألف صف ستكون p ≈ 0 دائمًا، فحجم الأثر وفترته هما المعلومة الحقيقية.
- [ ] الأثران لم يُجمعا: أثر البريد + أثر الصفحة الرئيسية ≠ أثرهما معًا. التأثير في نموذج log تضاعفي: `(1+a)(1+b) − 1`.
- [ ] لم تُستخدم كلمة «يسبب» في خانة «تثبته البيانات».
- [ ] لم يُستخدم `test.csv`، فلا يحتوي على `num_orders`.

## ما لا تثبته هذه المهارة

- **التكلفة والربح:** لا توجد بيانات تكلفة البريد ولا هامش الربح، فلا تقل «البريد مربح». قل «يرفع الطلب X%».
- **الطلب المسروق:** لا تعرف ما إذا كانت الزيادة جاءت على حساب وجبات أخرى في المركز نفسه (cannibalization). يمكن فحص ذلك جزئيًا بمقارنة إجمالي طلب المركز في أسابيع العروض.
- **الأثر بعد العرض:** لا تقيس هذه المهارة هل ينخفض الطلب في الأسبوع التالي للعرض. إن احتجت ذلك فأضف متغير الأداة مُزاحًا أسبوعًا (lag) داخل الزوج.
