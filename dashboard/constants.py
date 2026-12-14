REVIEWS_IN_DATASET = 4_185_052
GENERIC_CATS = {"Restaurants", "Food"}
PRICE_LABELS = {1: "$ · economico", 2: "$$ · medio", 3: "$$$ · alto", 4: "$$$$ · lusso"}
NO_RESULTS = "Nessun locale corrisponde ai filtri. Allarga la ricerca dalla barra laterale."

LDA_TOPICS = [
    ("Esperienza generale", ["place", "like", "ve", "don", "food", "just", "good", "time"]),
    ("Servizio e personale", ["great", "food", "service", "place", "good", "friendly", "amazing", "staff"]),
    ("Pizza, caffè e colazioni", ["pizza", "coffee", "good", "breakfast", "delicious", "cream", "great", "try"]),
    ("Piatti e ingredienti", ["chicken", "good", "ordered", "sauce", "salad", "cheese", "fried", "like"]),
    ("Ordini e tempi di attesa", ["food", "order", "time", "service", "just", "didn", "minutes", "came"]),
]

SAMPLE_REVIEWS = {
    "Positiva": "The pasta was fresh and delicious, and the homemade tiramisu made our night. Exceptional service!",
    "Negativa": "Worst dining experience ever. The food arrived cold after 50 minutes and the waiter was extremely rude.",
    "Mista": "The burgers were good but we waited almost an hour and nobody apologized for the delay.",
}

CM_NOTEBOOK = [[1677, 326], [106, 6891]]
UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.40, 0.60
CF_TOLERANCE = 0.002
