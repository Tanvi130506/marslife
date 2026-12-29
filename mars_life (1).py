import numpy as np
import pandas as pd
import streamlit as st

CAPACITY = 500
MUTATIONS = ["Radiation shield", "Cold resistance", "Toxin tolerance", "Water saver"]
THRESHOLD = 0.6  # a gene above this counts as a visible mutation


def simulate(harshness, water, rate, generations=100, seed=1):
    rng = np.random.default_rng(seed)
    genes = rng.uniform(0.1, 0.5, size=(100, 4))  # one column per mutation
    history = []
    for _ in range(generations):
        stress = np.maximum(0, np.array(harshness) - genes).sum(axis=1)
        survivors = genes[rng.random(len(genes)) < np.clip(1 - stress, 0, 1)]
        children = np.repeat(survivors, rng.poisson(water, len(survivors)), axis=0)
        children = np.clip(children + rng.normal(0, rate, children.shape), 0, 1)
        genes = np.vstack([survivors, children])
        if len(genes) > CAPACITY:
            genes = genes[rng.choice(len(genes), CAPACITY, replace=False)]
        history.append((genes > THRESHOLD).sum(axis=0))
    return genes, pd.DataFrame(history, columns=MUTATIONS)


st.title("MarsLife: watch microbes mutate")
side = st.sidebar
harshness = [
    side.slider("Radiation", 0.0, 1.0, 0.5),
    side.slider("Cold", 0.0, 1.0, 0.4),
    side.slider("Soil toxins", 0.0, 1.0, 0.3),
    side.slider("Dryness", 0.0, 1.0, 0.3),
]
water = side.slider("Water availability", 0.0, 1.0, 0.6)
rate = side.slider("Mutation strength", 0.0, 0.2, 0.05)
crew = side.number_input("Crew size", 1, 100, 4)

genes, history = simulate(harshness, water, rate)
tab1, tab2 = st.tabs(["Mutations", "Oxygen"])

with tab1:
    if len(genes) == 0:
        st.error("The colony died out. Lower the harshness or add water.")
    else:
        st.success(f"{len(genes)} microbes survived.")
        columns = st.columns(4)
        for column, name, count in zip(columns, MUTATIONS, history.iloc[-1]):
            column.metric(name, f"{count / len(genes):.0%}")
        st.subheader("Microbes carrying each mutation, by generation")
        st.line_chart(history)
        st.subheader("Final colony: each dot is one microbe")
        dots = pd.DataFrame(genes, columns=MUTATIONS)
        dots["Strongest mutation"] = np.where(
            genes.max(axis=1) > THRESHOLD,
            np.array(MUTATIONS)[genes.argmax(axis=1)],
            "None",
        )
        st.scatter_chart(dots, x="Radiation shield", y="Cold resistance", color="Strongest mutation")

with tab2:
    o2 = crew * 0.84  # kg per day, approximate
    st.write(f"Oxygen needed: {o2:.2f} kg per day")
    st.write(f"From CO2 electrolysis: {o2 * 2.75:.2f} kg of CO2 per day")
    st.write(f"From water electrolysis: {o2 * 1.125:.2f} kg of water per day")
