#!/usr/bin/env python3
"""
Comprehensive Insurance Dataset Analysis
========================================
This script provides complete exploratory data analysis and visualization
for the insurance dataset to understand all patterns and relationships.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_palette("husl")

class InsuranceAnalyzer:
    def __init__(self, data_path):
        """Initialize the analyzer with the dataset"""
        self.data_path = data_path
        self.df = None
        self.load_data()
    
    def load_data(self):
        """Load and prepare the dataset"""
        print("📊 Loading Insurance Dataset...")
        self.df = pd.read_csv(self.data_path)
        print(f"✅ Dataset loaded successfully: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        
    def basic_info(self):
        """Display basic information about the dataset"""
        print("\n" + "="*60)
        print("📋 DATASET OVERVIEW")
        print("="*60)
        
        print(f"Dataset Shape: {self.df.shape}")
        print(f"Memory Usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        print("\n🔍 Column Information:")
        print(self.df.info())
        
        print("\n📈 Statistical Summary:")
        print(self.df.describe())
        
        print("\n🧮 Missing Values:")
        missing = self.df.isnull().sum()
        print(missing[missing > 0] if missing.any() else "No missing values found! ✅")
        
        print("\n🏷️ Categorical Variables Distribution:")
        categorical_cols = ['sex', 'smoker', 'region']
        for col in categorical_cols:
            print(f"\n{col.upper()}:")
            print(self.df[col].value_counts())
    
    def distribution_analysis(self):
        """Create comprehensive distribution visualizations"""
        print("\n" + "="*60)
        print("📊 DISTRIBUTION ANALYSIS")
        print("="*60)
        
        # Numerical columns
        numerical_cols = ['age', 'bmi', 'children', 'charges']
        
        # Create subplots for distributions
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle('Distribution Analysis of Numerical Variables', fontsize=16, fontweight='bold')
        
        for i, col in enumerate(numerical_cols):
            # Histogram
            axes[0, i].hist(self.df[col], bins=30, alpha=0.7, color=sns.color_palette()[i])
            axes[0, i].set_title(f'Histogram: {col.title()}')
            axes[0, i].set_xlabel(col.title())
            axes[0, i].set_ylabel('Frequency')
            
            # Box plot
            sns.boxplot(y=self.df[col], ax=axes[1, i], color=sns.color_palette()[i])
            axes[1, i].set_title(f'Box Plot: {col.title()}')
            axes[1, i].set_ylabel(col.title())
        
        plt.tight_layout()
        plt.savefig('distribution_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Distribution analysis saved as 'distribution_analysis.png'")
        
        # Interactive distribution plots with Plotly
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Age Distribution', 'BMI Distribution', 
                          'Children Distribution', 'Charges Distribution']
        )
        
        for i, col in enumerate(numerical_cols):
            row = i // 2 + 1
            col_pos = i % 2 + 1
            
            fig.add_trace(
                go.Histogram(x=self.df[col], name=col.title(), 
                           opacity=0.7, nbinsx=30),
                row=row, col=col_pos
            )
        
        fig.update_layout(height=600, showlegend=False, 
                         title_text="Interactive Distribution Analysis")
        fig.write_html('interactive_distributions.html')
        print("✅ Interactive distributions saved as 'interactive_distributions.html'")
    
    def correlation_analysis(self):
        """Comprehensive correlation analysis"""
        print("\n" + "="*60)
        print("🔗 CORRELATION ANALYSIS")
        print("="*60)
        
        # Prepare data for correlation
        df_encoded = self.df.copy()
        df_encoded['sex'] = df_encoded['sex'].map({'male': 1, 'female': 0})
        df_encoded['smoker'] = df_encoded['smoker'].map({'yes': 1, 'no': 0})
        df_encoded = pd.get_dummies(df_encoded, columns=['region'], prefix='region')
        
        # Correlation matrix
        corr_matrix = df_encoded.corr()
        
        # Heatmap
        plt.figure(figsize=(12, 8))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   mask=mask, square=True, fmt='.2f')
        plt.title('Correlation Matrix Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Correlation heatmap saved as 'correlation_heatmap.png'")
        
        # Interactive correlation heatmap
        fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                       title="Interactive Correlation Matrix")
        fig.write_html('interactive_correlation.html')
        print("✅ Interactive correlation saved as 'interactive_correlation.html'")
        
        # Scatter plot matrix for key relationships
        key_vars = ['age', 'bmi', 'children', 'charges']
        fig = px.scatter_matrix(self.df, dimensions=key_vars, 
                               color='smoker', symbol='sex',
                               title="Scatter Matrix: Key Variables")
        fig.write_html('scatter_matrix.html')
        print("✅ Scatter matrix saved as 'scatter_matrix.html'")
    
    def charges_analysis(self):
        """Deep analysis of insurance charges (target variable)"""
        print("\n" + "="*60)
        print("💰 INSURANCE CHARGES ANALYSIS")
        print("="*60)
        
        # Charges by categorical variables
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Insurance Charges Analysis by Categories', fontsize=16, fontweight='bold')
        
        # By Sex
        sns.boxplot(data=self.df, x='sex', y='charges', ax=axes[0, 0])
        axes[0, 0].set_title('Charges by Sex')
        
        # By Smoker
        sns.boxplot(data=self.df, x='smoker', y='charges', ax=axes[0, 1])
        axes[0, 1].set_title('Charges by Smoker Status')
        
        # By Region
        sns.boxplot(data=self.df, x='region', y='charges', ax=axes[0, 2])
        axes[0, 2].set_title('Charges by Region')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # By Children
        sns.boxplot(data=self.df, x='children', y='charges', ax=axes[1, 0])
        axes[1, 0].set_title('Charges by Number of Children')
        
        # Violin plots for better distribution view
        sns.violinplot(data=self.df, x='smoker', y='charges', ax=axes[1, 1])
        axes[1, 1].set_title('Charges Distribution by Smoker (Violin)')
        
        # Age vs Charges scatter
        sns.scatterplot(data=self.df, x='age', y='charges', hue='smoker', ax=axes[1, 2])
        axes[1, 2].set_title('Age vs Charges (colored by Smoker)')
        
        plt.tight_layout()
        plt.savefig('charges_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Charges analysis saved as 'charges_analysis.png'")
        
        # Statistical tests
        print("\n📊 Statistical Tests:")
        
        # T-test for smoker vs non-smoker charges
        smoker_charges = self.df[self.df['smoker'] == 'yes']['charges']
        non_smoker_charges = self.df[self.df['smoker'] == 'no']['charges']
        t_stat, p_val = stats.ttest_ind(smoker_charges, non_smoker_charges)
        
        print(f"Smokers vs Non-smokers charges T-test:")
        print(f"  - Smokers average: ${smoker_charges.mean():,.2f}")
        print(f"  - Non-smokers average: ${non_smoker_charges.mean():,.2f}")
        print(f"  - T-statistic: {t_stat:.4f}")
        print(f"  - P-value: {p_val:.2e}")
        print(f"  - Significant difference: {'Yes' if p_val < 0.05 else 'No'}")
    
    def advanced_visualizations(self):
        """Create advanced statistical visualizations"""
        print("\n" + "="*60)
        print("🎨 ADVANCED VISUALIZATIONS")
        print("="*60)
        
        # 1. Pair plot with regression lines
        numerical_cols = ['age', 'bmi', 'children', 'charges']
        g = sns.PairGrid(self.df[numerical_cols + ['smoker']], hue='smoker')
        g.map_upper(sns.scatterplot, alpha=0.6)
        g.map_lower(sns.regplot, scatter_kws={'alpha': 0.6})
        g.map_diag(sns.histplot, kde=True, alpha=0.7)
        g.add_legend()
        plt.suptitle('Pair Plot with Regression Lines', y=1.02, fontsize=16, fontweight='bold')
        plt.savefig('advanced_pairplot.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Advanced pair plot saved as 'advanced_pairplot.png'")
        
        # 2. BMI categories analysis
        def categorize_bmi(bmi):
            if bmi < 18.5:
                return 'Underweight'
            elif bmi < 25:
                return 'Normal'
            elif bmi < 30:
                return 'Overweight'
            else:
                return 'Obese'
        
        self.df['bmi_category'] = self.df['bmi'].apply(categorize_bmi)
        
        # BMI categories visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('BMI Categories Analysis', fontsize=16, fontweight='bold')
        
        # BMI category distribution
        self.df['bmi_category'].value_counts().plot(kind='pie', ax=axes[0, 0], autopct='%1.1f%%')
        axes[0, 0].set_title('BMI Categories Distribution')
        axes[0, 0].set_ylabel('')
        
        # Charges by BMI category
        sns.boxplot(data=self.df, x='bmi_category', y='charges', ax=axes[0, 1])
        axes[0, 1].set_title('Charges by BMI Category')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # BMI vs Charges colored by smoker
        sns.scatterplot(data=self.df, x='bmi', y='charges', hue='smoker', 
                       style='sex', s=60, ax=axes[1, 0])
        axes[1, 0].set_title('BMI vs Charges (Smoker & Sex)')
        
        # Age groups analysis
        self.df['age_group'] = pd.cut(self.df['age'], bins=[0, 30, 50, 65], 
                                     labels=['Young (18-30)', 'Middle (31-50)', 'Senior (51+)'])
        
        sns.barplot(data=self.df, x='age_group', y='charges', hue='smoker', ax=axes[1, 1])
        axes[1, 1].set_title('Average Charges by Age Group and Smoker Status')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('advanced_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Advanced analysis saved as 'advanced_analysis.png'")
    
    def interactive_dashboard(self):
        """Create an interactive dashboard with Plotly"""
        print("\n" + "="*60)
        print("🎯 CREATING INTERACTIVE DASHBOARD")
        print("="*60)
        
        # Create subplot structure
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=['Charges Distribution', 'Age vs Charges',
                          'BMI vs Charges', 'Charges by Region',
                          'Smoker Impact', 'Children Impact'],
            specs=[[{"type": "histogram"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        # 1. Charges distribution
        fig.add_trace(
            go.Histogram(x=self.df['charges'], name='Charges Distribution', 
                        opacity=0.7, nbinsx=50),
            row=1, col=1
        )
        
        # 2. Age vs Charges scatter
        for smoker in self.df['smoker'].unique():
            df_smoker = self.df[self.df['smoker'] == smoker]
            fig.add_trace(
                go.Scatter(x=df_smoker['age'], y=df_smoker['charges'],
                          mode='markers', name=f'Smoker: {smoker}',
                          opacity=0.7),
                row=1, col=2
            )
        
        # 3. BMI vs Charges
        for smoker in self.df['smoker'].unique():
            df_smoker = self.df[self.df['smoker'] == smoker]
            fig.add_trace(
                go.Scatter(x=df_smoker['bmi'], y=df_smoker['charges'],
                          mode='markers', name=f'BMI-Smoker: {smoker}',
                          opacity=0.7),
                row=2, col=1
            )
        
        # 4. Charges by Region
        region_avg = self.df.groupby('region')['charges'].mean()
        fig.add_trace(
            go.Bar(x=region_avg.index, y=region_avg.values,
                  name='Avg Charges by Region'),
            row=2, col=2
        )
        
        # 5. Smoker Impact
        smoker_avg = self.df.groupby('smoker')['charges'].mean()
        fig.add_trace(
            go.Bar(x=smoker_avg.index, y=smoker_avg.values,
                  name='Avg Charges by Smoker Status'),
            row=3, col=1
        )
        
        # 6. Children Impact
        children_avg = self.df.groupby('children')['charges'].mean()
        fig.add_trace(
            go.Bar(x=children_avg.index.astype(str), y=children_avg.values,
                  name='Avg Charges by Children Count'),
            row=3, col=2
        )
        
        fig.update_layout(height=1000, showlegend=False,
                         title_text="Insurance Dataset Interactive Dashboard")
        
        fig.write_html('insurance_dashboard.html')
        print("✅ Interactive dashboard saved as 'insurance_dashboard.html'")
    
    def generate_insights(self):
        """Generate comprehensive insights and recommendations"""
        print("\n" + "="*80)
        print("🧠 KEY INSIGHTS AND BUSINESS RECOMMENDATIONS")
        print("="*80)
        
        # Calculate key statistics
        avg_charge = self.df['charges'].mean()
        median_charge = self.df['charges'].median()
        
        smoker_avg = self.df[self.df['smoker'] == 'yes']['charges'].mean()
        non_smoker_avg = self.df[self.df['smoker'] == 'no']['charges'].mean()
        smoker_multiplier = smoker_avg / non_smoker_avg
        
        print(f"📊 KEY STATISTICS:")
        print(f"  • Total records analyzed: {len(self.df):,}")
        print(f"  • Average insurance charge: ${avg_charge:,.2f}")
        print(f"  • Median insurance charge: ${median_charge:,.2f}")
        print(f"  • Charge range: ${self.df['charges'].min():,.2f} - ${self.df['charges'].max():,.2f}")
        
        print(f"\n🚬 SMOKING IMPACT:")
        print(f"  • Smokers average charge: ${smoker_avg:,.2f}")
        print(f"  • Non-smokers average charge: ${non_smoker_avg:,.2f}")
        print(f"  • Smokers pay {smoker_multiplier:.1f}x more than non-smokers!")
        print(f"  • Smoking percentage: {(self.df['smoker'] == 'yes').mean() * 100:.1f}%")
        
        # Age analysis
        age_corr = self.df[['age', 'charges']].corr().iloc[0, 1]
        print(f"\n👥 AGE INSIGHTS:")
        print(f"  • Age-charges correlation: {age_corr:.3f}")
        print(f"  • Average age: {self.df['age'].mean():.1f} years")
        print(f"  • Age range: {self.df['age'].min()}-{self.df['age'].max()} years")
        
        # BMI analysis
        bmi_corr = self.df[['bmi', 'charges']].corr().iloc[0, 1]
        obese_pct = (self.df['bmi'] >= 30).mean() * 100
        print(f"\n⚖️ BMI INSIGHTS:")
        print(f"  • BMI-charges correlation: {bmi_corr:.3f}")
        print(f"  • Obesity rate (BMI≥30): {obese_pct:.1f}%")
        print(f"  • Average BMI: {self.df['bmi'].mean():.1f}")
        
        # Regional analysis
        region_charges = self.df.groupby('region')['charges'].mean().sort_values(ascending=False)
        print(f"\n🗺️ REGIONAL INSIGHTS:")
        for region, avg in region_charges.items():
            pct = len(self.df[self.df['region'] == region]) / len(self.df) * 100
            print(f"  • {region.title()}: ${avg:,.2f} (avg) - {pct:.1f}% of customers")
        
        print(f"\n💡 BUSINESS RECOMMENDATIONS:")
        print(f"  1. 🎯 SMOKING CESSATION PROGRAMS: Implement comprehensive smoking")
        print(f"     cessation support - smokers cost {smoker_multiplier:.1f}x more to insure")
        print(f"  2. 📈 PREMIUM ADJUSTMENT: Consider age-based premium scaling")
        print(f"     (correlation: {age_corr:.3f})")
        print(f"  3. 🏃 WELLNESS PROGRAMS: Focus on BMI management - {obese_pct:.1f}% obesity rate")
        print(f"  4. 🗺️ REGIONAL STRATEGY: Customize approaches by region")
        print(f"     (${region_charges.iloc[0] - region_charges.iloc[-1]:,.0f} difference)")
        print(f"  5. 👨‍👩‍👧‍👦 FAMILY PLANS: Analyze family size impact on pricing strategy")
        
        # Risk scoring model
        print(f"\n🎯 HIGH-RISK CUSTOMER PROFILE:")
        high_risk = self.df[
            (self.df['smoker'] == 'yes') &
            (self.df['age'] > 45) &
            (self.df['bmi'] > 30)
        ]
        if len(high_risk) > 0:
            print(f"  • High-risk customers: {len(high_risk)} ({len(high_risk)/len(self.df)*100:.1f}%)")
            print(f"  • Average charge for high-risk: ${high_risk['charges'].mean():,.2f}")
            print(f"  • Risk multiplier: {high_risk['charges'].mean() / self.df['charges'].mean():.1f}x")
    
    def save_analysis_report(self):
        """Save a comprehensive analysis report"""
        print("\n" + "="*60)
        print("💾 SAVING ANALYSIS REPORT")
        print("="*60)
        
        # Calculate key statistics for report
        avg_charge = self.df['charges'].mean()
        smoker_avg = self.df[self.df['smoker'] == 'yes']['charges'].mean()
        non_smoker_avg = self.df[self.df['smoker'] == 'no']['charges'].mean()
        smoker_multiplier = smoker_avg / non_smoker_avg
        age_corr = self.df[['age', 'charges']].corr().iloc[0, 1]
        bmi_corr = self.df[['bmi', 'charges']].corr().iloc[0, 1]
        
        report = f"""
COMPREHENSIVE INSURANCE DATASET ANALYSIS REPORT
===============================================

Dataset Overview:
- Total Records: {len(self.df):,}
- Variables: {len(self.df.columns)}
- Date Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

Key Findings:
1. Smoking is the strongest predictor of high insurance charges (${smoker_multiplier:.1f}x multiplier)
2. Age shows positive correlation with charges (r = {age_corr:.3f})
3. BMI has moderate correlation with charges (r = {bmi_corr:.3f})
4. Regional variations exist in average charges
5. Gender shows minimal impact on charges

Statistical Summary:
{self.df.describe().to_string()}

Smoking Impact Analysis:
- Smokers average charge: ${smoker_avg:,.2f}
- Non-smokers average charge: ${non_smoker_avg:,.2f}
- Smoking rate: {(self.df['smoker'] == 'yes').mean() * 100:.1f}%

Files Generated:
- distribution_analysis.png: Histograms and box plots of all numerical variables
- correlation_heatmap.png: Correlation matrix visualization
- charges_analysis.png: Analysis of charges by different categories
- advanced_pairplot.png: Pair plot with regression lines
- advanced_analysis.png: BMI categories and age group analysis
- interactive_distributions.html: Interactive distribution plots
- interactive_correlation.html: Interactive correlation matrix
- scatter_matrix.html: Interactive scatter plot matrix
- insurance_dashboard.html: Comprehensive interactive dashboard
- insurance_analysis_report.txt: This detailed report

Business Recommendations:
1. Implement smoking cessation programs
2. Consider age-based premium adjustments
3. Focus on wellness programs for BMI management
4. Develop regional pricing strategies
5. Analyze family size impact on pricing

For detailed interactive visualizations, open the HTML files in your browser.
        """
        
        with open('insurance_analysis_report.txt', 'w') as f:
            f.write(report)
        
        print("✅ Analysis report saved as 'insurance_analysis_report.txt'")
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline"""
        print("🚀 Starting Comprehensive Insurance Dataset Analysis...")
        
        self.basic_info()
        self.distribution_analysis()
        self.correlation_analysis()
        self.charges_analysis()
        self.advanced_visualizations()
        self.interactive_dashboard()
        self.generate_insights()
        self.save_analysis_report()
        
        print("\n" + "="*80)
        print("🎉 ANALYSIS COMPLETE!")
        print("="*80)
        print("📊 Generated Files:")
        print("  • 5 PNG images: High-quality static visualizations")
        print("  • 4 HTML files: Interactive dashboards and plots") 
        print("  • 1 TXT report: Comprehensive analysis summary")
        print("\n💡 Next Steps:")
        print("  • Open HTML files in your browser for interactive exploration")
        print("  • Review PNG images for detailed static analysis")
        print("  • Read the analysis report for business insights")
        print("  • Use findings to inform business decisions")

# Main execution
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = InsuranceAnalyzer("insurance.csv")
    
    # Run complete analysis
    analyzer.run_complete_analysis()
