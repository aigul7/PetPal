# PetPal chat in Streamlit (the UI framework named in the project brief).
# It talks to the same FastAPI server as the React app, so the agent, memory, cart and approvals are shared.
# Run: streamlit run streamlit_chat.py --server.port 8502   (the FastAPI server must already run on port 8000)
import time
import uuid

import requests
import streamlit as st

API = 'http://localhost:8000'

st.set_page_config(page_title='PetPal chat', page_icon='🐾', layout='centered')


# ---------- helpers ----------
def wait_for(job_id, timeout=300):
    """Long agent turns run as background jobs on the server: ask every 2 seconds until the answer is ready."""
    start = time.time()
    while time.time() - start < timeout:
        r = requests.get(f'{API}/api/job/{job_id}', timeout=30).json()
        if r.get('done'):
            return r['result']
        time.sleep(2)
    return {'answer': 'Sorry, the agent took too long. Please try again.', 'error': True}


def post_job(path, payload):
    try:
        job = requests.post(f'{API}{path}', json=payload, timeout=30).json()['job']
        return wait_for(job)
    except Exception as e:
        return {'answer': f'Could not reach the PetPal server: {e}', 'error': True}


@st.cache_data(show_spinner=False)
def product_image(pid):
    # images are fetched here on the server side, because the browser can't reach localhost on Colab
    try:
        r = requests.get(f'{API}/api/img/{pid}', timeout=20)
        return r.content if r.ok else None
    except Exception:
        return None


def show_reply(reply):
    tags = []
    if reply.get('route') == 'vet':
        tags.append('🩺 vet safety')
    elif reply.get('route'):
        tags.append('🛍 shop')
    tags += reply.get('tools', [])
    if reply.get('checked'):
        tags.append('✓ edited by fact checker')
    if tags:
        st.caption(' · '.join(tags))
    if reply.get('answer'):
        st.markdown(reply['answer'])
    products = reply.get('products') or []
    if products:
        cols = st.columns(min(len(products), 3))
        for col, p in zip(cols * 2, products[:6]):
            with col:
                img = product_image(p['id'])
                if img:
                    st.image(img)
                title = p['title'] if len(p['title']) <= 60 else p['title'][:57].rstrip() + '...'
                st.caption(f"{title}  \n${p['price']:.2f} · {p['rating']}★ · {p['id']}")


def add_reply(reply):
    st.session_state.msgs.append({'role': 'assistant', 'reply': reply})
    st.session_state.pending = reply.get('pending')
    st.session_state.cart = reply.get('cart', st.session_state.cart)


# ---------- state ----------
if 'msgs' not in st.session_state:
    st.session_state.msgs = []
    st.session_state.thread = uuid.uuid4().hex[:8]
    st.session_state.pending = None
    st.session_state.cart = {'items': [], 'total': 0}
    st.session_state.uploader_key = 0

# ---------- sidebar ----------
with st.sidebar:
    st.title('🐾 PetPal')
    st.write('A shopping assistant for cats and dogs.')
    user = st.text_input('Your name (pet memory is saved per user)', value='guest').strip().lower() or 'guest'
    photo = st.file_uploader('Attach a photo of your pet or of a product', type=['jpg', 'jpeg', 'png'],
                             key=f'photo_{st.session_state.uploader_key}')
    if photo:
        st.image(photo, caption='Will be sent with your next message')
    if st.button('New chat'):
        st.session_state.msgs, st.session_state.pending = [], None
        st.session_state.thread = uuid.uuid4().hex[:8]
        st.rerun()
    st.divider()
    cart = st.session_state.cart
    st.subheader(f"🛒 Cart ({len(cart['items'])})")
    for it in cart['items']:
        st.caption(f"{it['title'][:45]} · ${it['price']:.2f} × {it.get('quantity', 1)}")
    if cart['items']:
        st.write(f"**Total: ${cart['total']:.2f}**")

# ---------- chat history ----------
st.header('Chat with PetPal')
if not st.session_state.msgs:
    st.caption('Tip: ask about products, reviews or pet safety, or attach a photo of your pet in the sidebar and ask what would suit it.')

for m in st.session_state.msgs:
    with st.chat_message(m['role']):
        if m['role'] == 'user':
            if m.get('photo'):
                st.image(m['photo'], width=180)
            st.markdown(m['text'])
        else:
            show_reply(m['reply'])

# ---------- human in the loop: the agent paused before adding to the cart ----------
if st.session_state.pending:
    st.warning('🛒 ' + st.session_state.pending.get('question', 'Approve this action?'))
    yes, no = st.columns(2)
    for col, answer in [(yes, 'yes'), (no, 'no')]:
        if col.button(answer.capitalize(), key=f'approve_{answer}'):
            with st.spinner('PetPal is working...'):
                add_reply(post_job('/api/approve', {'user': user, 'thread': st.session_state.thread, 'answer': answer}))
            st.rerun()

# ---------- new message ----------
text = st.chat_input('Ask about products, reviews, safety, or your pet...', disabled=bool(st.session_state.pending))
if text:
    image_id, photo_bytes = None, None
    if photo:
        photo_bytes = photo.getvalue()
        try:
            r = requests.post(f'{API}/api/upload', files={'file': (photo.name, photo_bytes, photo.type)}, timeout=60)
            image_id = r.json().get('image_id')
        except Exception as e:
            st.error(f'Photo upload failed: {e}')
        st.session_state.uploader_key += 1      # clear the uploader, the photo goes with this message only
    st.session_state.msgs.append({'role': 'user', 'text': text, 'photo': photo_bytes})
    with st.spinner('PetPal is thinking... (agent turns can take up to a minute)'):
        add_reply(post_job('/api/chat', {'user': user, 'thread': st.session_state.thread,
                                         'text': text, 'image_id': image_id}))
    st.rerun()
