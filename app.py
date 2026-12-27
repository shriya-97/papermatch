import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

@st.cache_resource  
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def clean(q):
    return q.replace("POSET", "partially ordered set")



st.title("PaperMatch")

old = st.text_area("Older paper, one question per line")
new = st.text_area("Newer paper, one question per line")

if st.button("Find similar questions"): 
    old_list = old.splitlines()
    new_list = new.splitlines()
    old_list = [q for q in old_list if q.strip()]
    new_list = [q for q in new_list if q.strip()]

    if old_list and new_list:
        model = load_model()
        old_vectors = model.encode([clean(q) for q in old_list])
        new_vectors = model.encode([clean(q) for q in new_list])
        scores = cosine_similarity(old_vectors,new_vectors)

        for i in range(len(old_list)): 
            for j in range(len(new_list)): 
                if scores[i][j] >= 0.60:
                    st.write(round(float(scores[i][j]),2))
                    st.write("Older:", old_list[i])
                    st.write("Newer:", new_list[j])

else:
    st.warning("Paste questions in both boxes.")