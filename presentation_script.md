# 🎥 Cineplex Hackathon: Slide Deck & Video Script

*This document contains the exact slides you need to create in Canva/PowerPoint and what you should say in your YouTube video.*

---

## 🎯 Important Strategy Notes for the Video
- **Keep it under 3 minutes:** Judges are busy. Be clear, energetic, and concise.
- **Focus on Business, not just Code:** Don't explain *how* Random Forest works mathmatically; explain *why* you chose it (Explainable AI) and what the result means for Cineplex's bottom line.
- **Show, Don't Tell:** When you talk about the insights, show the EDA graphs or the Feature Importance chart on screen.

---

## 📄 Slide Deck Content (Ensure this is exported as a PDF)

### Slide 1: Title Slide
- **Visual:** Your Project Name, Your Name, Hackathon Logo.
- **Text:** "Data-Driven Concession Optimization & Customer Retention"

### Slide 2: The Problem
- **Visual:** Icons representing movie tickets and popcorn.
- **Text:** 
  - Theaters make the highest margins on concessions, not tickets.
  - How do we predict customer retention and identify high-value demographics for targeted marketing?

### Slide 3: The Data & Methodology
- **Visual:** A simple flowchart (Data -> Cleaning -> Model).
- **Text:**
  - Dataset: Cinema Hall Ticket Sales & Customer Behavior
  - Cleaning: Handled missing values, engineered spend proxy features.
  - EDA: Analyzed distribution of 'Purchase Again' against Age and Group Size.

### Slide 4: The Advanced Predictive Engine
- **Visual:** The "K-Means Customer Segments" plot alongside the "SHAP Summary" chart.
- **Text:** 
  - Segments: We clustered audiences using Unsupervised Learning (K-Means) before prediction.
  - Model: We trained an **XGBoost Classifier** (Gradient Boosting) for maximum predictive power.
  - Insight: We utilized **SHAP values** for Explainable AI—showing not just *what* matters, but exactly *how* it impacts an individual customer's decision.

### Slide 5: Key Business Insights
- **Visual:** Bullet points with the correlation heatmap or a large stats callout.
- **Text:**
  - **Group Size matters:** Larger groups are significantly more likely to return.
  - **Ticket Price tiering:** Customers buying premium seats show different retention patterns.

### Slide 6: The Impact (Actionable Recommendation)
- **Visual:** An icon of a family/group and a coupon/voucher.
- **Text:** 
  - **Recommendation to Cineplex:** Create bundled "Group Concession Packages" targeting groups of 3+.
  - Provide automated return-visit incentives for Standard ticket holders to increase retention rates.

---

## 🎙️ YouTube Video Presentation Script

**(0:00 - 0:20) Introduction & Problem**
> "Hi judges, I’m [Your Name], and for this hackathon, I focused on a critical challenge for Cineplex: How do we maximize customer retention and concession revenue using data? Theaters make their best margins at the concession stand, so predicting *who* will return and *why* is the key to profitability."

**(0:20 - 1:00) Data & Methodology**
> "To solve this, I built an end-to-end data pipeline using the 'Cinema Hall Ticket Sales' dataset. First, I cleaned the dataset, handling missing values and engineering new features to represent a customer's total spend potential based on their group size. For my Exploratory Data Analysis, I generated correlation heatmaps using Seaborn to visualize how demographics like Age and Group Size relate to the likelihood of a repeat purchase."

**(1:00 - 1:40) The Predictive Engine & Explainable AI**
> *(Show Slide 4 with the K-Means and SHAP Summary Chart)*
> "For our predictive engine, I went beyond standard models. First, I used Unsupervised Learning—specifically K-Means Clustering—to segment our demographic data. Then, to maximize predictive power, I trained an XGBoost Classifier, which is an industry-standard gradient boosting framework. But accuracy isn't enough; we need to know *why*. So, I implemented SHAP values—a state-of-the-art Explainable AI technique based on game theory. Unlike generic feature importance, SHAP shows us the precise, directional impact of every single metric on an individual customer's decision to return."

**(1:40 - 2:30) Insights & Business Impact**
> *(Show Slide 5 & 6)*
> "So, what is the business impact? My model proves that larger groups are significantly more likely to return. Based on this, my actionable recommendation to Cineplex management is to launch targeted 'Group Concession Packages' for parties of 3 or more. Furthermore, we can use this model in the background to automatically send return-visit incentives to high-risk standard ticket holders. This is how we turn a purely technical model into actual revenue."

**(2:30 - 2:45) Conclusion**
> "My complete, fully executed Jupyter Notebook and methodology are available in my public GitHub repository. Thank you to Cineplex, RBC, and Deloitte for this amazing challenge!"
