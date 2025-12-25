import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Music Recommender", layout="wide")

# 1. Load Data with Caching
@st.cache_data
def load_data():
    matrix = pd.read_pickle("model/feature_matrix.pkl")
    metadata = pd.read_pickle("model/metadata.pkl")
    return matrix, metadata

matrix, metadata = load_data()

# 2. UI Header
st.title("Spotify Song Recommendation System")
st.write("Select a song you like, and we'll find similar vibes.")

# 3. Sidebar/Dropdown for Selection
# We'll use a search box for track names
song_list = metadata['track_name'].values
selected_song_name = st.selectbox("Type or select a song:", song_list)

# 4. Recommendation System
if st.button("Get Recommendations"):
    # Find the track_id for the selected name 
    # (Handling potential duplicates by taking the first one)
    seed_track_id = metadata[metadata['track_name'] == selected_song_name].index[0]
    
    seed_vector = matrix.loc[[seed_track_id]]
    similarities = cosine_similarity(seed_vector, matrix)[0]
    
    # Get top 6 (1 is the song itself)
    top_indices = similarities.argsort()[-6:][::-1]
    
    st.subheader(f"Because you liked: {selected_song_name}")
    
    # 5. Display Results in Columns
    cols = st.columns(5)
    
    count = 0
    for idx in top_indices:
        tid = matrix.index[idx]
        if tid == seed_track_id: continue # Skip the seed song
        
        if count < 5:
            with cols[count]:
                st.info(f"**{metadata.loc[tid, 'track_name']}**")
                st.write(f"👤 {metadata.loc[tid, 'artists']}")
                st.caption(f"Genre: {metadata.loc[tid, 'track_genre']}")
                st.write(f"Score: {similarities[idx]:.2f}")
            count += 1