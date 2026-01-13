# Chatbot - Pravilnik o korištenju umjetne inteligencije na FER-u

Ovo je jednostavan chatbot koji odgovara na pitanja vezana uz dokument\
**"Politika primjerenog korištenja umjetne inteligencije na FER-u"**.

Chatbot koristi RAG (Retrieval-Augmented Generation) pristup: 
- dokument se učitava iz PDF-a,
- dijeli se u manje dijelove (chunkove),
- sprema se u FAISS vektorsku bazu,
- na upit korisnika pronalaze se najrelevantniji dijelovi pravilnika,
- odgovor se generira isključivo na temelju tih dijelova.

Aplikacija je dostupna online putem Streamlit platforme. 
Za pokretanje je nužan OpenAI API key.

## Pokretanje lokalno

1.  Kloniraj repozitorij:

    ``` bash
    git clone https://github.com/JuMa555/fer-ai-chatbot.git
    cd fer-ai-chatbot
    ```

2.  Napravi virtualno okruženje i instaliraj ovisnosti:

    ``` bash
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    ```

3.  Postavi OpenAI API key:

    ``` bash
    set OPENAI_API_KEY=sk-...
    ```

4.  Pokreni aplikaciju:

    ``` bash
    streamlit run app.py
    ```
