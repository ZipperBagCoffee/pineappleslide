"""Example data for the gallery: the archetypes of ticket D001_T005.

    SAMPLES = {"<archetype>": function}      function(options) -> (pandas.DataFrame, fields)

Each function looks at the registry item's draw_options and returns data that suits them.
The numbers are made up, fixed, and small enough to read on a contact sheet. Where a
picture needs a number the registry does not compute (a total, a net score, a conversion
rate), the sample carries it as its own column, because a drawing function prints only
what is in the data.
"""

import pandas as pd


def _frame(**columns):
    return pd.DataFrame(columns)


REGIONS = ["Seoul", "Gyeonggi", "Busan", "Incheon", "Daegu", "Daejeon", "Gwangju", "Ulsan"]


# ------------------------------------------------------------------ bar

def bar(options):
    if options.get("indent_levels"):                                           # CH-0108 hierarchical bars
        data = _frame(
            division=["Consumer", "Consumer", "Consumer", "Enterprise", "Enterprise", "Enterprise", "Public"],
            line=[None, "Mobile", "Home", None, "Cloud", "Security", None],
            revenue=[620.0, 410.0, 210.0, 480.0, 300.0, 180.0, 140.0])
        return data, {"category": ["division", "line"], "value": "revenue"}
    references = options.get("reference_lines") or []
    if references == [-30, 20]:                                                # CH-1113 tumour response waterfall
        change = [42.0, 31.0, 18.0, 9.0, 4.0, -6.0, -12.0, -19.0, -27.0, -33.0, -41.0, -48.0, -56.0, -64.0, -78.0]
        response = ["Progression" if value >= 20 else "Response" if value <= -30 else "Stable" for value in change]
        data = _frame(patient=["P%02d" % (index + 1) for index in range(len(change))], change=change, response=response)
        return data, {"category": "patient", "value": "change", "color": "response"}
    if "overall" in references:                                                # CH-1176 error analysis by slice
        data = _frame(slice=["New users", "Mobile web", "Tablet", "Returning", "Desktop"],
                      error_rate=[14.2, 11.8, 9.1, 6.4, 5.2], n=[820, 2140, 310, 5630, 3980],
                      low=[11.9, 10.5, 6.2, 5.8, 4.5], high=[16.7, 13.2, 12.6, 7.1, 5.9], overall=[7.9] * 5)
        return data, {"category": "slice", "value": "error_rate", "n": "n", "lower": "low", "upper": "high"}
    if "significance_limit" in references:                                     # CH-2022 Pareto of standardized effects
        data = _frame(term=["Temperature", "Pressure", "Temp x Pressure", "Speed", "Catalyst", "Speed x Catalyst"],
                      effect=[8.4, 5.9, 3.1, 2.2, 1.4, 0.6], significance_limit=[2.57] * 6)
        return data, {"category": "term", "value": "effect"}
    if options.get("transform") == "top_n_other":                              # CH-0003, CH-1160: top N plus the rest
        data = _frame(product=["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Others (14 products)"],
                      revenue=[310.0, 262.0, 188.0, 141.0, 97.0, 236.0])
        return data, {"category": "product", "value": "revenue"}
    if "orientation" not in options:                                           # CH-0012 bar with target marker
        data = _frame(team=["North", "East", "South", "West", "Central"],
                      actual=[118.0, 96.0, 104.0, 71.0, 88.0], target=[110.0, 100.0, 95.0, 90.0, 85.0])
        return data, {"category": "team", "value": "actual", "target": "target"}
    if options.get("orientation") == "v":                                      # CH-0001 column chart
        return _frame(region=REGIONS[:6], sales=[251.2, 412.0, 151.9, 388.5, 120.3, 198.4]), \
            {"category": "region", "value": "sales"}
    return _frame(region=REGIONS, sales=[151.9, 412.0, 96.7, 251.2, 388.5, 88.1, 198.4, 120.3]), \
        {"category": "region", "value": "sales"}                               # CH-0002 and other sorted bars


# ------------------------------------------------------------------ magnitude, ranking, deviation

def grouped_bar(options):
    if options.get("arrangement") == "overlapped":                             # CH-0005 actual in front of plan
        data = _frame(quarter=["Q1", "Q2", "Q3", "Q4"], Actual=[82.0, 95.0, 101.0, 118.0], Plan=[80.0, 90.0, 105.0, 110.0])
        return data, {"category": "quarter", "value": "Actual", "reference": "Plan"}
    if "orientation" not in options:                                           # CH-1097 uplift by percentile
        data = _frame(decile=["Top 10%", "20%", "30%", "40%", "50%"],
                      Treated=[14.2, 11.6, 9.8, 8.1, 7.0], Control=[9.1, 8.4, 7.9, 7.2, 6.8],
                      uplift=[5.1, 3.2, 1.9, 0.9, 0.2], n=[2000, 2000, 2000, 2000, 2000])
        return data, {"category": "decile", "value": ["Treated", "Control"], "difference": "uplift", "n": "n"}
    data = _frame(region=["Seoul", "Busan", "Daegu", "Incheon"] * 3,
                  year=["2023"] * 4 + ["2024"] * 4 + ["2025"] * 4,
                  sales=[310.0, 190.0, 120.0, 150.0, 352.0, 214.0, 131.0, 171.0, 412.0, 251.0, 152.0, 198.0])
    return data, {"category": "region", "series": "year", "value": "sales"}    # CH-0004


def diverging_bar(options):
    if options.get("baseline") == "reference":                                 # CH-2089 tornado
        data = pd.DataFrame({"driver": ["Price", "Volume", "Unit cost", "FX rate", "Discount rate"],
                             "Low case": [72.0, 81.0, 88.0, 93.0, 96.0], "High case": [131.0, 118.0, 111.0, 108.0, 103.0],
                             "Base case": [100.0] * 5})
        return data, {"category": "driver", "value": ["Low case", "High case"], "reference": "Base case"}
    if options.get("layout") == "back_to_back":
        if options.get("sort") == "none":                                      # CH-0071 population pyramid
            ages = ["70+", "60-69", "50-59", "40-49", "30-39", "20-29", "10-19", "0-9"]
            data = _frame(age=ages * 2, sex=["Men"] * 8 + ["Women"] * 8,
                          people=[2.1, 3.4, 4.2, 4.0, 3.5, 3.3, 2.4, 1.9, 2.9, 3.6, 4.2, 3.9, 3.3, 3.0, 2.2, 1.8])
            return data, {"category": "age", "series": "sex", "value": "people"}
        data = pd.DataFrame({"skill": ["Analysis", "Coding", "Writing", "Design", "Sales"],   # CH-0059 butterfly
                             "Team A": [82.0, 74.0, 61.0, 45.0, 38.0], "Team B": [64.0, 88.0, 52.0, 71.0, 49.0]})
        return data, {"category": "skill", "value": ["Team A", "Team B"]}
    if options.get("transform") == "log_odds_ratio":                           # CH-2134 keyness
        data = _frame(word=["refund", "delay", "broken", "support", "price", "fast", "easy", "love"],
                      group=["Detractors"] * 4 + ["Promoters"] * 4,
                      log_odds=[-2.4, -1.9, -1.6, -0.8, 0.6, 1.5, 1.8, 2.6])
        return data, {"category": "word", "series": "group", "value": "log_odds"}
    if options.get("color_by") == "favourable":                                # CH-0060 variance bar
        data = pd.DataFrame({"account": ["Revenue", "Material cost", "Labour cost", "Marketing", "Logistics"],
                             "vs plan": [42.0, 18.0, -9.0, -14.0, 6.0], "favourable": [True, False, True, True, False]})
        return data, {"category": "account", "value": "vs plan", "favourable": "favourable"}
    data = pd.DataFrame({"region": REGIONS, "Change vs last year (%)": [12.4, -3.1, 8.6, -7.9, 4.2, -1.5, 15.3, -10.2]})
    return data, {"category": "region", "value": "Change vs last year (%)"}    # CH-0057


def lollipop(options):
    if options.get("orientation") == "v":                                      # CH-1012 Cook's distance
        distance = [0.1, 0.1, 0.2, 0.1, 0.1, 0.1, 1.2, 0.1, 0.1, 0.2, 0.1, 0.1, 0.2, 0.1, 0.1,
                    0.1, 0.7, 0.1, 0.1, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1, 0.3, 0.1, 0.1, 0.1]
        data = _frame(observation=list(range(1, 31)), cooks_distance=distance, threshold=[0.5] * 30)
        return data, {"category": "observation", "value": "cooks_distance"}
    if options.get("color_by") == "favourable":                                # CH-0061 relative variance pin
        data = pd.DataFrame({"account": ["Revenue", "Material cost", "Labour cost", "Marketing", "Logistics"],
                             "vs plan (%)": [4.2, 6.1, -2.8, -11.5, 3.4], "favourable": [True, False, True, True, False]})
        return data, {"category": "account", "value": "vs plan (%)", "favourable": "favourable"}
    products = ["Product %s" % letter for letter in "ABCDEFGHIJKL"]
    data = _frame(product=products, score=[61.0, 88.0, 47.0, 73.0, 92.0, 55.0, 68.0, 39.0, 81.0, 76.0, 44.0, 59.0])
    return data, {"category": "product", "value": "score"}                     # CH-0007


def dot_plot(options):
    if options.get("transform") == "top_n":                                    # CH-1140 enrichment dot plot
        data = _frame(pathway=["Cell cycle", "DNA repair", "Apoptosis", "Glycolysis", "Autophagy", "Translation"],
                      gene_ratio=[0.31, 0.27, 0.22, 0.18, 0.15, 0.11], adjusted_p=[0.001, 0.004, 0.009, 0.018, 0.031, 0.046],
                      count=[42, 35, 28, 21, 16, 9])
        return data, {"category": "pathway", "value": "gene_ratio", "color": "adjusted_p", "size": "count"}
    data = _frame(region=REGIONS, satisfaction=[82.1, 79.4, 84.6, 80.2, 78.3, 83.0, 81.5, 77.9])
    return data, {"category": "region", "value": "satisfaction"}               # CH-0008


def dumbbell(options):
    if options.get("connect") is False:                                        # CH-1094 covariate balance
        data = _frame(covariate=["Age", "Prior spend", "Tenure", "Region", "Device", "Plan"],
                      Unadjusted=[0.42, 0.35, 0.28, 0.19, 0.12, 0.08], Adjusted=[0.04, 0.06, 0.03, 0.05, 0.02, 0.01],
                      threshold=[0.1] * 6)
        return data, {"category": "covariate", "value_a": "Unadjusted", "value_b": "Adjusted"}
    data = pd.DataFrame({"region": REGIONS[:6], "2023": [61.0, 55.0, 48.0, 52.0, 44.0, 39.0],
                         "2025": [74.0, 58.0, 63.0, 47.0, 51.0, 55.0]})
    return data, {"category": "region", "value_a": "2023", "value_b": "2025"}  # CH-0009, CH-0010


def slope(options):
    if options.get("summary") == "difference_with_ci":
        # Student interval on the paired differences, default level from methods/limits.yaml.
        data = _frame(Unit=list("ABCDEFGHIJKL"), Before=[3, 4, 5, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                      After=[6, 9, 8, 7, 10, 9, 13, 11, 14, 12, 13, 17],
                      difference=3.75, lower=2.88792974071, upper=4.61207025929, interval_level=.95)
        return data, {"category": "Unit", "value": "Before", "value2": "After"}
    data = _frame(region=["Seoul", "Busan", "Daegu", "Incheon", "Gwangju"] * 2, year=["2023"] * 5 + ["2025"] * 5,
                  share=[31.0, 24.5, 18.0, 14.2, 9.1, 36.4, 21.0, 19.5, 10.3, 12.8])
    return data, {"category": "region", "time": "year", "value": "share"}      # CH-0022


def bullet(options):
    if options.get("mode") == "progress":                                      # CH-0119 progress bar
        data = _frame(goal=["Onboarding", "Migration", "Training", "Rollout"], done_pct=[100.0, 72.0, 45.0, 118.0],
                      milestone=[100.0, 80.0, 60.0, 100.0])
        return data, {"category": "goal", "value": "done_pct", "target": "milestone"}
    data = _frame(measure=["Revenue", "Profit", "Orders", "New customers"], actual=[270.0, 195.0, 230.0, 160.0],
                  target=[250.0, 210.0, 240.0, 150.0], poor=[150.0] * 4, fair=[225.0] * 4, good=[300.0] * 4)
    return data, {"category": "measure", "value": "actual", "target": "target",
                  "band_limit": ["poor", "fair", "good"]}                      # CH-0011


def radar(options):
    data = _frame(product=["Model A", "Model B", "Model C", "Model D", "Model E", "Model F"],
                  Speed=[8.0, 6.0, 7.0, 5.0, 9.0, 4.0], Range=[6.0, 9.0, 5.0, 7.0, 4.0, 8.0],
                  Comfort=[7.0, 5.0, 9.0, 6.0, 5.0, 7.0], Price=[5.0, 7.0, 6.0, 8.0, 3.0, 9.0],
                  Safety=[9.0, 6.0, 8.0, 7.0, 6.0, 5.0], Design=[6.0, 8.0, 7.0, 4.0, 8.0, 6.0])
    measures = ["Speed", "Range", "Comfort", "Price", "Safety", "Design"]
    if not options.get("small_multiples"):
        data = data.head(2)                                                    # CH-0015: two polygons at most
    return data, {"series": "product", "value": measures}                      # CH-2126 keeps all six stars


def funnel(options):
    data = _frame(stage=["Visited", "Signed up", "Activated", "Subscribed", "Renewed"],
                  users=[12000.0, 4800.0, 2640.0, 1320.0, 990.0], from_previous=[None, 40.0, 55.0, 50.0, 75.0])
    return data, {"stage": "stage", "value": "users", "rate": "from_previous"}     # CH-0088



# ------------------------------------------------------------------ part to whole

LIKERT_LEVELS = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]
LIKERT_SHARES = {"Tools are easy to use": [4.0, 10.0, 16.0, 44.0, 26.0],
                 "I get help quickly": [8.0, 17.0, 20.0, 37.0, 18.0],
                 "Releases are stable": [15.0, 26.0, 21.0, 28.0, 10.0],
                 "Docs are up to date": [22.0, 31.0, 19.0, 21.0, 7.0]}


def _likert():
    items, levels, shares, net, sizes = [], [], [], [], []
    for index, (item, row) in enumerate(LIKERT_SHARES.items()):
        for level, share in zip(LIKERT_LEVELS, row):
            items.append(item)
            levels.append(level)
            shares.append(share)
            net.append(row[3] + row[4] - row[0] - row[1])
            sizes.append(412 - 9 * index)
    return _frame(statement=items, answer=levels, share=shares, net_positive=net, n=sizes)


def stacked_bar(options):
    if options.get("summary_label") == "nps":                                  # CH-2131 NPS breakdown
        data = _frame(group=["Detractors", "Passives", "Promoters"], share=[21.0, 31.0, 48.0],
                      NPS=[27.0] * 3, n=[1200] * 3, previous_nps=[19] * 3)
        return data, {"series": "group", "value": "share", "summary": "NPS", "n": "n"}
    if options.get("stack") == "diverging" or options.get("summary_label") == "net_positive":   # CH-0058, CH-2130
        return _likert(), {"category": "statement", "series": "answer", "value": "share",
                           "summary": "net_positive", "n": "n"}
    if options.get("single_bar"):                                              # CH-0052 single stacked bar
        data = _frame(channel=["Online store", "Retail partners", "Direct sales", "Other"], revenue=[46.0, 27.0, 19.0, 8.0])
        return data, {"series": "channel", "value": "revenue"}
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    data = _frame(quarter=[quarter for quarter in quarters for _ in range(3)],
                  product=["Subscriptions", "Services", "Hardware"] * 4,
                  revenue=[120.0, 60.0, 30.0, 135.0, 62.0, 28.0, 150.0, 70.0, 26.0, 172.0, 75.0, 31.0],
                  total=[210.0] * 3 + [225.0] * 3 + [246.0] * 3 + [278.0] * 3)
    return data, {"category": "quarter", "series": "product", "value": "revenue", "total": "total"}   # CH-0050, CH-0051


def pie(options):
    if options.get("half"):                                                    # CH-0049 seats
        data = _frame(party=["Party A", "Party B", "Party C", "Party D", "Independent"],
                      seats=[142, 98, 37, 15, 8], majority=[151] * 5)
        return data, {"category": "party", "value": "seats"}
    data = _frame(channel=["Online store", "Retail partners", "Direct sales", "Other"], revenue=[138.0, 81.0, 57.0, 24.0])
    return data, {"category": "channel", "value": "revenue"}                   # CH-0047, CH-0048


def waffle(options):
    if options.get("layout") == "unit_rows":                                   # CH-0013 pictogram
        data = _frame(site=["Plant A", "Plant B", "Plant C", "Plant D"], robots=[60, 45, 25, 10])
        return data, {"category": "site", "value": "robots"}
    data = _frame(status=["Renewed", "Downgraded", "Cancelled"], share=[67.0, 12.0, 21.0])
    return data, {"category": "status", "value": "share"}                      # CH-0053


def packed_circles(options):
    if options.get("nested"):                                                  # CH-0104 circle packing
        data = _frame(division=["Consumer"] * 4 + ["Enterprise"] * 4 + ["Public"] * 3,
                      product=["Mobile", "Home", "TV", "Audio", "Cloud", "Security", "Network", "Consulting",
                               "Transit", "Health", "Education"],
                      revenue=[410.0, 210.0, 120.0, 45.0, 300.0, 180.0, 95.0, 60.0, 140.0, 70.0, 35.0])
        return data, {"category": ["division", "product"], "value": "revenue"}
    data = _frame(market=["Korea", "Japan", "Vietnam", "Thailand", "Singapore"], users=[5200.0, 2100.0, 640.0, 310.0, 85.0])
    return data, {"category": "market", "value": "users"}                      # CH-0014


def venn(options):
    data = _frame(used=["Web", "App", "Store", "Web & App", "Web & Store", "App & Store", "Web & App & Store"],
                  customers=[420, 310, 180, 240, 60, 45, 90])
    return data, {"set": "used", "count": "customers"}                         # CH-0055



# ------------------------------------------------------------------ table and number

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def table(options):
    if options.get("cell_icons") == "harvey_ball":                             # CH-0121
        vendors = ["Vendor A", "Vendor B", "Vendor C", "Vendor D"]
        criteria = ["Coverage", "Ease of use", "Security", "Support", "Cost"]
        levels = [4, 3, 4, 2, 1, 3, 4, 2, 3, 3, 2, 2, 3, 4, 4, 1, 3, 2, 2, 4]
        data = _frame(vendor=[vendor for vendor in vendors for _ in criteria], criterion=criteria * 4, level=levels)
        return data, {"row": "vendor", "column": "criterion", "value": "level"}
    if options.get("cell_icons") == "status":                                  # CH-0120
        data = _frame(project=["Billing revamp", "Data platform", "Mobile app", "Partner portal", "Search"],
                      Schedule=["good", "warning", "good", "critical", "good"],
                      Budget=["good", "good", "warning", "warning", "good"],
                      Quality=["warning", "good", "good", "critical", "good"])
        return data, {"row": "project", "value": ["Schedule", "Budget", "Quality"]}
    if options.get("cell_shading"):                                            # CH-0113
        products = ["Alpha", "Bravo", "Charlie", "Delta", "Echo"]
        months = MONTHS[:6]
        rates = [2.1, 2.4, 2.9, 3.4, 3.8, 4.1, 1.8, 1.9, 2.2, 2.1, 2.5, 2.8, 3.2, 3.0, 2.7, 2.4, 2.2, 1.9,
                 1.2, 1.5, 1.4, 1.8, 2.6, 3.3, 2.6, 2.5, 2.7, 2.6, 2.8, 2.7]
        data = _frame(product=[product for product in products for _ in months], month=months * 5, return_rate=rates)
        return data, {"row": "product", "column": "month", "value": "return_rate"}
    data = pd.DataFrame({"region": ["Seoul", "Gyeonggi", "Busan", "Incheon", "Daegu", "Total"],    # CH-0112
                         "Revenue": [412.0, 388.5, 251.2, 198.4, 151.9, 1402.0],
                         "Orders": [18240, 17105, 11020, 9034, 6688, 62087],
                         "Margin %": [31.2, 28.4, 26.9, 30.1, 24.7, 28.9],
                         "Manager": ["J. Kim", "S. Lee", "M. Park", "H. Choi", "Y. Jung", ""]})
    return data, {"row": "region", "value": ["Revenue", "Orders", "Margin %", "Manager"]}


def sparkline_table(options):
    trend = {"Seoul": [31, 33, 32, 35, 36, 38, 37, 40, 42, 41, 44, 46],
             "Busan": [22, 21, 23, 22, 21, 20, 21, 19, 20, 18, 19, 17],
             "Daegu": [12, 12, 13, 15, 14, 16, 18, 17, 19, 22, 21, 24],
             "Incheon": [18, 19, 17, 18, 20, 19, 18, 19, 18, 19, 20, 19]}
    region = [name for name in trend for _ in MONTHS]
    month = MONTHS * len(trend)
    monthly = [float(value) for series in trend.values() for value in series]
    if options.get("columns"):                                                 # CH-0129 variance table
        scalars = {"Seoul": (46.0, 42.0, 4.0, 9.5), "Busan": (17.0, 21.0, -4.0, -19.0),
                   "Daegu": (24.0, 20.0, 4.0, 20.0), "Incheon": (19.0, 20.0, -1.0, -5.0)}
        data = pd.DataFrame({"region": region, "month": month, "12 months": monthly,
                             "Actual": [scalars[name][0] for name in region], "Plan": [scalars[name][1] for name in region],
                             "vs plan": [scalars[name][2] for name in region], "vs plan %": [scalars[name][3] for name in region]})
        return data, {"row": "region", "time": "month", "actual": "Actual", "reference": "Plan",
                      "absolute_variance": "vs plan", "relative_variance": "vs plan %", "sparkline": "12 months"}
    if options.get("cell_mark") == "line":                                     # CH-0115 sparkline
        data = pd.DataFrame({"region": region, "month": month, "Orders, 12 months": monthly})
        return data, {"row": "region", "time": "month", "value": "Orders, 12 months"}
    data = pd.DataFrame({"product": ["Alpha", "Bravo", "Charlie", "Delta", "Echo"],
                         "Owner": ["J. Kim", "S. Lee", "M. Park", "H. Choi", "Y. Jung"],
                         "Revenue": [310.0, 262.0, 188.0, 141.0, 97.0], "vs plan": [24.0, -18.0, 6.0, -31.0, 12.0]})
    return data, {"row": "product", "text": ["Owner"], "value": ["Revenue", "vs plan"]}   # CH-0114


def kpi_tiles(options):
    revenue = [61.2, 63.0, 62.4, 65.1, 66.8, 66.1, 68.9, 70.2, 71.5, 70.8, 73.4, 75.9]
    if options.get("delta"):                                                   # CH-0117 KPI card
        data = pd.DataFrame({"month": MONTHS, "Net revenue (KRW bn)": revenue, "plan": [72.0] * 12})
        return data, {"value": "Net revenue (KRW bn)", "comparison": "plan", "trend": "Net revenue (KRW bn)"}
    data = pd.DataFrame({"month": MONTHS[-1:], "Renewal rate in 2025 (%)": [87.4], "Customers who renewed": [2618.0]})
    return data, {"value": ["Renewal rate in 2025 (%)", "Customers who renewed"]}   # CH-0116



# ------------------------------------------------------------------ small multiples

def _wave(index, period, size):
    """A fixed zigzag, so the samples need no random numbers."""
    step = index % period
    return size * (step if step <= period / 2 else period - step) / (period / 2)


def small_multiples(options):
    layout, panel = options.get("layout", "grid"), options.get("panel", "any")
    if layout == "matrix":                                                     # CH-0083 scatterplot matrix
        index = range(36)
        price = [20.0 + 2.0 * i + _wave(i, 7, 9.0) for i in index]
        data = _frame(price=price, rating=[4.8 - 0.03 * i + _wave(i, 5, 0.6) for i in index],
                      delivery_days=[2.0 + _wave(i, 9, 4.0) + 0.02 * i for i in index],
                      reorder_rate=[62.0 - 0.6 * i + _wave(i, 4, 8.0) for i in index],
                      segment=["Retail" if i % 2 else "Business" for i in index])
        return data, {"y": ["price", "rating", "delivery_days", "reorder_rate"], "color": "segment"}
    if layout == "geo_grid":                                                   # CH-0133 geo-grid
        cells = {"ICN": (0, 0), "SEL": (0, 1), "GWN": (0, 2), "DJN": (1, 1), "DGU": (1, 2), "GWJ": (2, 0), "BSN": (2, 2), "JEJ": (3, 0)}
        frames = []
        for order, (code, (line, column)) in enumerate(cells.items()):
            for year in range(2019, 2026):
                frames.append((code, line, column, year, 40.0 + 3.0 * order + (year - 2019) * (order - 3.0) + _wave(year + order, 4, 5.0)))
        data = pd.DataFrame(frames, columns=["region", "grid_row", "grid_column", "year", "index_value"])
        return data, {"panel": "region", "x": "year", "y": "index_value", "grid_row": "grid_row", "grid_column": "grid_column"}
    if layout == "tiers":                                                      # CH-0127 multi-tier chart
        data = _frame(quarter=["Q1", "Q2", "Q3", "Q4", "Q1 next", "Q2 next"], revenue=[210.0, 225.0, 246.0, 278.0, 262.0, 290.0],
                      margin_pct=[28.0, 29.5, 27.1, 31.0, 30.2, 32.4], vs_plan=[6.0, -4.0, 9.0, 14.0, -8.0, 5.0])
        return data, {"x": "quarter", "y": ["revenue", "margin_pct", "vs_plan"]}
    if layout == "rows":                                                       # CH-2068 stacked time-series panel
        hours = pd.date_range("2026-03-02", periods=48, freq="h")
        data = _frame(time=hours, temperature=[71.0 + _wave(i, 24, 6.0) for i in range(48)],
                      pressure=[2.1 + _wave(i, 12, 0.4) for i in range(48)],
                      vibration=[0.8 + _wave(i, 5, 0.3) + (1.4 if 30 <= i <= 33 else 0.0) for i in range(48)])
        data["Event"] = data.time.where(data.time.index.isin([30, 34]))
        return data, {"x": "time", "y": ["temperature", "pressure", "vibration"]}
    if options.get("by") == "position_in_cycle":                               # CH-0039 cycle plot
        frames = [(quarter, year, 80.0 + 14.0 * order + 2.5 * (year - 2020) * (order + 1) + _wave(year + order, 3, 4.0))
                  for order, quarter in enumerate(["Q1", "Q2", "Q3", "Q4"]) for year in range(2020, 2026)]
        data = pd.DataFrame(frames, columns=["quarter", "year", "orders"])
        return data, {"panel": "quarter", "x": "year", "y": "orders"}
    if panel == "bar" and options.get("share_category_axis"):                  # CH-0006 split bars
        data = _frame(region=["Seoul", "Gyeonggi", "Busan", "Incheon", "Daegu"], revenue=[412.0, 388.5, 251.2, 198.4, 151.9],
                      orders=[182.4, 171.1, 110.2, 90.3, 66.9], margin_pct=[31.2, 28.4, 26.9, 30.1, 24.7])
        return data, {"x": "region", "y": ["revenue", "orders", "margin_pct"]}
    if panel == "bar":                                                         # CH-2136 topic top terms
        topics = {"Delivery (41% of comments)": ["late", "courier", "tracking", "damaged", "refund"],
                  "Pricing (33%)": ["price", "discount", "coupon", "expensive", "plan"],
                  "App (26%)": ["login", "crash", "update", "slow", "screen"]}
        weights = [0.31, 0.24, 0.18, 0.12, 0.08, 0.28, 0.22, 0.2, 0.14, 0.07, 0.35, 0.21, 0.16, 0.11, 0.09]
        data = _frame(topic=[topic for topic in topics for _ in range(5)],
                      term=[term for terms in topics.values() for term in terms], weight=weights)
        return data, {"panel": "topic", "x": "term", "y": "weight"}
    if panel == "line":                                                        # CH-1060 seasonal diagnostic
        frames = [(quarter, year, [-8.0, 3.0, 11.0, -6.0][order] + 0.6 * (year - 2020) * (1 if order % 2 else -1) + _wave(year + order, 3, 1.5))
                  for order, quarter in enumerate(["Q1", "Q2", "Q3", "Q4"]) for year in range(2020, 2026)]
        data = pd.DataFrame(frames, columns=["quarter", "year", "seasonal"])
        return data, {"panel": "quarter", "x": "year", "y": "seasonal"}
    regions = ["Seoul", "Gyeonggi", "Busan", "Incheon", "Daegu", "Daejeon"]     # CH-0122, CH-1048: same measure, shared scale
    frames = [(region, week, 30.0 + 6.0 * order + (week - 1) * (2.2 - 0.8 * order) + _wave(week + order, 4, 5.0))
              for order, region in enumerate(regions) for week in range(1, 13)]
    data = pd.DataFrame(frames, columns=["region", "week", "visits"])
    return data, {"panel": "region", "x": "week", "y": "visits"}


SAMPLES = {
    "bar": bar,
    "grouped_bar": grouped_bar,
    "diverging_bar": diverging_bar,
    "lollipop": lollipop,
    "dot_plot": dot_plot,
    "dumbbell": dumbbell,
    "slope": slope,
    "bullet": bullet,
    "radar": radar,
    "funnel": funnel,
    "stacked_bar": stacked_bar,
    "pie": pie,
    "waffle": waffle,
    "packed_circles": packed_circles,
    "venn": venn,
    "table": table,
    "sparkline_table": sparkline_table,
    "kpi_tiles": kpi_tiles,
    "small_multiples": small_multiples,
}
