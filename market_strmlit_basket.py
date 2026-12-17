
import streamlit as st
import pandas as pd

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# Page configuration
st.set_page_config(
    page_title="Market Basket Analysis",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Market Basket Analysis")
st.write("Product Recommendation using Apriori Algorithm")

# Create transaction dataset
transactions = [
    ['Milk', 'Bread', 'Butter'],
    ['Milk', 'Bread'],
    ['Milk', 'Butter'],
    ['Bread', 'Butter'],
    ['Milk', 'Bread', 'Butter'],
    ['Milk', 'Eggs'],
    ['Bread', 'Eggs'],
    ['Milk', 'Bread', 'Eggs'],
    ['Milk', 'Bread', 'Butter', 'Eggs'],
    ['Bread', 'Butter']
]

# Display transactions
st.subheader("1. Transaction Dataset")

df = pd.DataFrame({
    "Transaction ID": range(1, len(transactions) + 1),
    "Products": [", ".join(t) for t in transactions]
})

st.dataframe(df, use_container_width=True)

# User settings
st.subheader("2. Apriori Settings")

col1, col2 = st.columns(2)

with col1:
    min_support = st.slider(
        "Minimum Support",
        min_value=0.1,
        max_value=1.0,
        value=0.2,
        step=0.05
    )

with col2:
    min_confidence = st.slider(
        "Minimum Confidence",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.05
    )

# Convert transactions into one-hot encoding
te = TransactionEncoder()

te_array = te.fit(transactions).transform(transactions)

basket_df = pd.DataFrame(
    te_array,
    columns=te.columns_
)

st.subheader("3. One-Hot Encoded Data")
st.dataframe(basket_df, use_container_width=True)

# Apply Apriori Algorithm
frequent_itemsets = apriori(
    basket_df,
    min_support=min_support,
    use_colnames=True
)

st.subheader("4. Frequent Itemsets")

if frequent_itemsets.empty:
    st.warning("No frequent itemsets found. Reduce minimum support.")

else:
    frequent_itemsets["Products"] = frequent_itemsets[
        "itemsets"
    ].apply(lambda x: ", ".join(sorted(x)))

    st.dataframe(
        frequent_itemsets[
            ["Products", "support"]
        ],
        use_container_width=True
    )

    # Generate association rules
    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence
    )

    st.subheader("5. Association Rules")

    if rules.empty:
        st.warning(
            "No association rules found. Reduce minimum confidence."
        )

    else:
        rules["Antecedents"] = rules["antecedents"].apply(
            lambda x: ", ".join(sorted(x))
        )

        rules["Consequents"] = rules["consequents"].apply(
            lambda x: ", ".join(sorted(x))
        )

        result = rules[
            [
                "Antecedents",
                "Consequents",
                "support",
                "confidence",
                "lift"
            ]
        ]

        st.dataframe(
            result.round(3),
            use_container_width=True
        )

        st.subheader("6. Best Product Recommendations")

        best_rule = rules.sort_values(
            by="lift",
            ascending=False
        ).iloc[0]

        st.success(
            f"If customer buys "
            f"{', '.join(sorted(best_rule['antecedents']))}, "
            f"recommend "
            f"{', '.join(sorted(best_rule['consequents']))}"
        )

        st.metric(
            "Best Rule Lift",
            round(best_rule["lift"], 3)
        )

        st.metric(
            "Best Rule Confidence",
            f"{best_rule['confidence'] * 100:.2f}%"
        )
