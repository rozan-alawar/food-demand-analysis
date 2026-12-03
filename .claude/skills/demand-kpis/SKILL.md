---
name: demand-kpis
description: Compute the standard demand KPIs for the meal-delivery data — weekly total orders and trend, share and Pareto by category/meal/cuisine, center performance by center_type and op_area, and per-meal demand volatility (CV) with safety-stock sizing. Use for analysis questions 1, 2, 3 and 6, or requests like "احسب مؤشرات الطلب", "أي الوجبات متذبذبة", "أداء المراكز", "weekly demand trend".
---

# demand-kpis: مؤشرات الطلب

تعرّف هذه المهارة **مرة واحدة** كيف يُحسب كل مؤشر طلب في المشروع، حتى تخرج الأرقام نفسها في كل notebook وفي التقرير والعرض.

## متى تُستخدم

| سؤال التحليل | القسم |
| --- | --- |
| 1. تغيّر إجمالي الطلب أسبوعيًا | [أ] الطلب الأسبوعي |
| 2. الفئات والوجبات الأعلى | [ب] الحصص وقاعدة 80% |
| 3. المراكز ونوعها | [ج] أداء المراكز |
| 6. الوجبات المتذبذبة | [د] التذبذب والمخزون الاحتياطي |

## 0. الجدول الموحّد (ابدأ به دائمًا)

```python
import numpy as np, pandas as pd
from scipy import stats

train   = pd.read_csv("data/raw/train.csv")
centers = pd.read_csv("data/raw/fulfilment_center_info.csv")
meals   = pd.read_csv("data/raw/meal_info.csv")

n0 = len(train)
df = (train.merge(centers, on="center_id", how="left", validate="many_to_one")
           .merge(meals,   on="meal_id",   how="left", validate="many_to_one"))
assert len(df) == n0, "الربط غيّر عدد الصفوف"
assert df[["center_type", "category"]].notna().all().all(), "مركز أو وجبة بلا بيانات"
df["promo"] = (df["emailer_for_promotion"] | df["homepage_featured"]).astype(int)
```

**قاعدة الغياب:** الصف غير الموجود يعني أن الوجبة **لم تُعرض** في ذلك المركز في ذلك الأسبوع، لا أن طلبها صفر. لا تستخدم `fill_value=0` عند حساب المتوسطات أو التذبذب.

## [أ] الطلب الأسبوعي (السؤال 1)

```python
weekly = df.groupby("week").agg(orders=("num_orders", "sum"),
                                rows=("id", "size")).reset_index()
weekly["wow_change_pct"] = weekly["orders"].pct_change() * 100
weekly["rolling_4w"]     = weekly["orders"].rolling(4).mean()
weekly["z"] = (weekly["orders"] - weekly["orders"].mean()) / weekly["orders"].std()

weekly_cv = weekly["orders"].std() / weekly["orders"].mean()
half = weekly["week"] <= weekly["week"].max() // 2
growth_pct = (weekly.loc[~half, "orders"].mean() / weekly.loc[half, "orders"].mean() - 1) * 100
outliers = weekly.loc[weekly["z"].abs() > 2.5]
```

| المؤشر | التعريف |
| --- | --- |
| `orders` | مجموع `num_orders` في الأسبوع |
| `wow_change_pct` | التغير عن الأسبوع السابق % |
| `rolling_4w` | متوسط متحرك 4 أسابيع، وهو الخط الذي يُرسم مع السلسلة |
| `weekly_cv` | تذبذب الطلب الإجمالي |
| `growth_pct` | متوسط النصف الثاني من الفترة مقابل النصف الأول |

**قبل تفسير أي أسبوع شاذ** (`|z| > 2.5`) قارن عمود `rows` بالأسابيع المجاورة:
- إذا انخفض `rows` بالنسبة نفسها تقريبًا، فالسبب نقص في البيانات أو وجبات لم تُعرض، وليس انخفاضًا في الطلب.
- إذا بقي `rows` ثابتًا تقريبًا، فهو تغير حقيقي في الطلب. صِفه، ولا تخترع له سببًا (لا توجد تواريخ حقيقية).

## [ب] الحصص وقاعدة 80% (السؤال 2)

```python
def share(df, by):
    s = (df.groupby(by)["num_orders"].sum()
           .sort_values(ascending=False).to_frame("orders"))
    s["share_pct"]     = s["orders"] / s["orders"].sum() * 100
    s["cum_share_pct"] = s["share_pct"].cumsum()
    return s

by_category = share(df, "category")
by_cuisine  = share(df, "cuisine")
by_meal     = share(df, "meal_id").join(meals.set_index("meal_id"))
n_meals_80  = int((by_meal["cum_share_pct"] < 80).sum() + 1)
```

الجملة للعميل: «**N وجبة من أصل 51** تصنع 80% من الطلب». استخدم `n_meals_80` كما يخرج من الكود.

## [ج] أداء المراكز (السؤال 3)

المؤشر الأساسي هو **متوسط الطلب الأسبوعي للمركز**، لا المجموع، لأن عدد الأسابيع النشطة قد يختلف بين المراكز.

```python
cw  = df.groupby(["center_id", "week"])["num_orders"].sum().reset_index()
cen = (cw.groupby("center_id")["num_orders"]
         .agg(avg_weekly_orders="mean", weeks_active="size")
         .join(centers.set_index("center_id")[["center_type", "op_area", "city_code"]]))
cen["orders_per_op_area"] = cen["avg_weekly_orders"] / cen["op_area"]

by_type = cen.groupby("center_type")["avg_weekly_orders"].agg(["count", "median", "mean"])
kw = stats.kruskal(*[g["avg_weekly_orders"] for _, g in cen.groupby("center_type")])
rho = stats.spearmanr(cen["op_area"], cen["avg_weekly_orders"])
```

- **«هل يختلف الأداء حسب النوع؟»** أجب باختبار Kruskal-Wallis، واذكر عدد المراكز في كل نوع. النوع B فيه 15 مركزًا فقط.
- **انتبه للمتغير الخفي:** إذا كانت مساحة التشغيل (`op_area`) تختلف بين الأنواع وترتبط بقوة بالطلب، فقد يكون فرق الأنواع في الحقيقة فرق مساحة. قارن `orders_per_op_area` بين الأنواع أيضًا، واذكر ذلك في خانة «تفسير محتمل».

## [د] التذبذب والمخزون الاحتياطي (السؤال 6)

### المستوى 1: الوجبة على مستوى الشركة

```python
def volatility(d):
    mw = d.groupby(["meal_id", "week"])["num_orders"].sum().unstack()   # NaN = لم تُعرض
    v = pd.DataFrame({"weeks_offered": mw.notna().sum(axis=1),
                      "mean_weekly":   mw.mean(axis=1),
                      "std_weekly":    mw.std(axis=1)})
    v["cv"] = v["std_weekly"] / v["mean_weekly"]
    return v

vol = (volatility(df)
       .join(volatility(df[df["promo"] == 0])["cv"].rename("cv_no_promo"))
       .join(df.groupby("meal_id")["promo"].mean().rename("promo_share"))
       .join(meals.set_index("meal_id")))
vol["cv_band"] = pd.cut(vol["cv"], [0, 0.3, 0.6, np.inf],
                        labels=["مستقرة", "متوسطة", "متذبذبة"])
```

### المستوى 2: المركز × الوجبة (وهو مستوى قرار الشراء الفعلي)

```python
pc = df.groupby(["center_id", "meal_id"])["num_orders"].agg(["mean", "std", "size"])
pc = pc[pc["size"] >= 20]                         # أزواج بتاريخ كافٍ فقط
pc["cv"] = pc["std"] / pc["mean"]
pc["safety_stock_95"] = 1.65 * pc["std"]         # مخزون احتياطي لمستوى خدمة ~95%
meal_pair_cv = pc.groupby("meal_id")["cv"].median()
```

### قواعد التفسير

- **افصل التذبذب المخطط عن غير المخطط.** قارن `cv` بـ `cv_no_promo`. إذا انخفض التذبذب كثيرًا عند استبعاد أسابيع العروض، فمصدره العروض نفسها. والعروض تقررها الشركة مسبقًا، فالحل هو **تنسيق تقويم التسويق مع طلب المواد**، لا زيادة المخزون الاحتياطي. هذه توصية مختلفة تمامًا، فلا تخلط بينهما.
- **التذبذب على مستوى الشركة أقل منه في المراكز:** التذبذب يتعادل جزئيًا بين المراكز، فـ CV على مستوى المركز×الوجبة أعلى عادةً. قرار الشراء يُتخذ في المركز، فاستخدم المستوى 2 لتوصيات المخزون.
- **`weeks_offered` أقل من 145:** الوجبة غابت أسابيع. اذكر ذلك بجانب CV، ولا تقارنها مباشرة بوجبة معروضة طوال الفترة.
- **`safety_stock_95`** يفترض طلبًا قريبًا من التوزيع الطبيعي وتقديرًا جيدًا للمتوسط. قدّمه للعميل كـ«نقطة بداية تُضبط بالتجربة»، لا كرقم نهائي.

## شكل المخرجات

| الرسم | الملف |
| --- | --- |
| الطلب الأسبوعي + المتوسط المتحرك، والأسابيع الشاذة معلّمة | `reports/figures/q1_weekly_orders.png` |
| أعمدة أفقية لحصة الفئات، مرتبة | `reports/figures/q2_category_share.png` |
| منحنى باريتو للوجبات، وخط 80% | `reports/figures/q2_meal_pareto.png` |
| Box plot لمتوسط الطلب الأسبوعي حسب نوع المركز | `reports/figures/q3_center_type.png` |
| نقاط: CV مقابل CV بدون عروض لكل وجبة، والخط y=x | `reports/figures/q6_volatility.png` |

## فحوصات إلزامية

- [ ] `assert len(df) == n0` نجح بعد الربط.
- [ ] لا يوجد `fill_value=0` في حساب أي متوسط أو انحراف معياري.
- [ ] مجموع `share_pct` = 100.
- [ ] كل رقم في النص مأخوذ من متغير في الكود، لا مكتوب يدويًا.
- [ ] كل أسبوع شاذ فُحص عمود `rows` الخاص به قبل وصفه.
- [ ] كل مقارنة بين أنواع المراكز تذكر عدد المراكز في كل نوع.
