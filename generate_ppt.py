from pptx import Presentation
from pptx.util import Inches, Pt

prs = Presentation()

# Slide 1: Title
slide_layout = prs.slide_layouts[0] # Title slide layout
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
subtitle = slide.placeholders[1]
title.text = "Cineplex Concession Optimization"
subtitle.text = "Data-Driven Customer Retention Strategy\nHackathon Submission"

# Slide 2: The Main Problem
slide_layout = prs.slide_layouts[1] # Title and Content
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
title.text = "🎯 What Is The Main Problem?"
body = slide.shapes.placeholders[1].text_frame
body.text = "Theaters make the highest margins on concessions, not tickets."
p = body.add_paragraph()
p.text = "Goal: Which customers will come back again?"
p.level = 1
p = body.add_paragraph()
p.text = "By predicting customer retention (Purchase_Again) based on demographics and group spending habits, Cineplex can target marketing campaigns efficiently."
p.level = 1

# -- NEW SLIDES WITH GRAPHS --

# Slide 2A: Advanced Pairplot Insights
slide_layout_blank = prs.slide_layouts[5] # Title Only layout for full images
slide = prs.slides.add_slide(slide_layout_blank)
title = slide.shapes.title
title.text = "Data Overview: Advanced Pairplot"
try:
    slide.shapes.add_picture("advanced_pairplot.png", Inches(0.5), Inches(1.5), height=Inches(5.5))
except Exception as e:
    print(f"Skipping pairplot: {e}")

# Slide 2B: Feature Distributions
slide = prs.slides.add_slide(slide_layout_blank)
title = slide.shapes.title
title.text = "Demographic Breakdowns (Feature Distributions)"
try:
    slide.shapes.add_picture("feature_distributions.png", Inches(0.5), Inches(2), width=Inches(9))
except Exception as e:
    print(f"Skipping distributions: {e}")

# Slide 2C: Customer Segmentation
slide = prs.slides.add_slide(slide_layout_blank)
title = slide.shapes.title
title.text = "Unsupervised AI: K-Means Customer Clusters"
try:
    slide.shapes.add_picture("kmeans_clusters_insights.png", Inches(0.5), Inches(1.5), width=Inches(9))
except Exception as e:
    print(f"Skipping kmeans: {e}")

# Slide 2D: What Matters Most
slide = prs.slides.add_slide(slide_layout_blank)
title = slide.shapes.title
title.text = "Model Focus: Feature Importance"
try:
    slide.shapes.add_picture("feature_importance.png", Inches(1), Inches(1.5), height=Inches(5.5))
except Exception as e:
    print(f"Skipping feature importance: {e}")

# Slide 2E: The Bottom Line
slide = prs.slides.add_slide(slide_layout_blank)
title = slide.shapes.title
title.text = "The Business Result: Retention Rates"
try:
    slide.shapes.add_picture("retention_plot.png", Inches(1), Inches(1.5), height=Inches(5.5))
except Exception as e:
    print(f"Skipping retention plot: {e}")

# -- RESUME ORIGINAL SLIDES --

# Slide 3: What We Actually Built
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
title.text = "🛠 What Did We Actually Build?"
body = slide.shapes.placeholders[1].text_frame
body.text = "An end-to-end Machine Learning Pipeline in Jupyter Notebook:"
p = body.add_paragraph()
p.text = "1. Data Processing & Feature Engineering (created 'Estimated_Group_Spend')"
p.level = 1
p = body.add_paragraph()
p.text = "2. Unsupervised Customer Segmentation (K-Means Clustering into 3 behavioral segments)"
p.level = 1
p = body.add_paragraph()
p.text = "3. Predictive Modeling & Explainability (XGBoost + SHAP values)"
p.level = 1

# Slide 4: Technical Strength
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
title.text = "📈 Why Our Project Is Technically Strong"
body = slide.shapes.placeholders[1].text_frame
body.text = "Best-in-Class Algorithm: Upgraded to XGBoost (Gradient Boosting)."
p = body.add_paragraph()
p.text = "Hyper-Parameter Tuning: RandomizedSearchCV with 5-Fold Cross Validation."
p.level = 1
p = body.add_paragraph()
p.text = "Rigorous Evaluation: Used Precision, Recall, and F-1 scores (not just accuracy) to minimize False Positives."
p.level = 1
p = body.add_paragraph()
p.text = "Explainable AI (XAI): Used SHAP values to calculate the precise directional impact of metrics."
p.level = 1

# Slide 5: Ethics
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
title.text = "⚖ Ethics & Responsibility"
body = slide.shapes.placeholders[1].text_frame
body.text = "No Black-Box AI: SHAP provides complete mathematical transparency to business leaders."
p = body.add_paragraph()
p.text = "Fairness: The model strictly relies on transactional data and non-sensitive demographics (age range, spending, group size) to prevent unfair profiling."
p.level = 1

# Slide 6: Business Growth
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
title.text = "💼 How The Business Will Grow"
body = slide.shapes.placeholders[1].text_frame
body.text = "Actionable Insights derived from our XGBoost and K-Means models:"
p = body.add_paragraph()
p.text = "Targeted Bundling: 'Group Concession Packages' directly targeting groups of 3+ (our data shows highest retention here)."
p.level = 1
p = body.add_paragraph()
p.text = "Automated Re-Engagement: Trigger return-visit discounts immediately to high-risk solitary standard ticket holders."
p.level = 1

prs.save("Cineplex_Hackathon_Presentation.pptx")
print("Successfully generated Cineplex_Hackathon_Presentation.pptx")
