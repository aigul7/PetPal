"""PetPal web app backend (FastAPI).

Serves the React shop (static/index.html) and a small JSON API around the Part 4 agent (petpal_core)
and the Part 4b Deep Agent (deep_agent). It runs inside Colab next to the models, and a free
Cloudflare quick tunnel makes it reachable from the browser.
"""
import html, io, json, os, re, threading, time, uuid
import numpy as np
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

import petpal_core as pp
import deep_agent as da

APP_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = f'{pp.DATA_DIR}/product_images'
# the catalog file calls the rating 'average_rating' (search results call it 'rating'): add the same names here
if 'rating' not in pp.catalog.columns:
    pp.catalog['rating'] = pp.catalog['average_rating'].fillna(0).astype(float)
pp.catalog['rating_number'] = pp.catalog['rating_number'].fillna(0).astype(int)
CAT = pp.catalog.drop_duplicates('parent_asin').set_index('parent_asin')
LOCK = threading.Lock()      # one LLM run at a time: free API limits and one shared GPU
KITS = {}                    # kit id -> (user, thread)

app = FastAPI(title='PetPal')

# get_reviews also returns the average of the few reviews it shows; the agent sometimes quoted it as the product's
# rating (e.g. 4.5 instead of 4.4). The app removes that field, so the agent can only use the catalog rating.
_reviews_func = pp.get_reviews.func
def _reviews_without_avg(*args, **kwargs):
    text = _reviews_func(*args, **kwargs)
    try:
        data = json.loads(text)
        for r in data:
            r.pop('avg_rating_of_shown', None)
        return json.dumps(data)
    except Exception:      # not the usual JSON list: return it unchanged
        return text
pp.get_reviews.func = _reviews_without_avg

# A few items in the Amazon data are for other animals (e.g. a parrot harness listed under cats/dogs).
# Hide them from every search, for the shop page AND the agent's tools (they call pp.search_hybrid).
OTHER_ANIMALS = re.compile(r'\b(parrots?|birds?|budgies?|cockatiels?|rabbits?|bunn(y|ies)|hamsters?|guinea pigs?|ferrets?|'
                           r'chinchillas?|rats?|mice|gerbils?|fish|aquariums?|reptiles?|turtles?|tortoises?|lizards?|snakes?|chickens?|horses?)\b', re.I)
CAT_DOG = re.compile(r'\b(cats?|kittens?|kitty|dogs?|pupp(y|ies)|canine|feline)\b', re.I)
_search_hybrid = pp.search_hybrid
def _search_cats_dogs_only(*args, **kwargs):
    return [h for h in _search_hybrid(*args, **kwargs)
            if not (OTHER_ANIMALS.search(str(h['title'])) and not CAT_DOG.search(str(h['title'])))]
pp.search_hybrid = _search_cats_dogs_only


# ---------- background jobs ----------
# The free Cloudflare tunnel closes any request after 100 s (error 524), but an agent turn can take longer
# when the free Groq tier makes us wait. So long calls run in a background thread: the browser gets a job id
# right away and asks /api/job/<id> every 2 seconds until the result is ready.
JOBS = {}

def start_job(fn, *args):
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {'done': False}
    def work():
        try:
            result = fn(*args)
        except Exception as e:
            result = {'error': busy_message(e)}
        JOBS[jid] = {'done': True, 'result': result, 'finished': time.time()}
    threading.Thread(target=work, daemon=True).start()
    return {'job': jid}

@app.get('/api/job/{jid}')
def job(jid: str):
    if jid not in JOBS:
        raise HTTPException(404, 'Unknown job')
    return JOBS[jid]


# ---------- helpers ----------
def card(pid):
    p = pp.LAST_PRODUCTS.get(pid)
    if p is None:
        if pid not in CAT.index:
            return None
        p = {'parent_asin': pid, **CAT.loc[pid].to_dict()}
    return {'id': pid, 'title': str(p['title']), 'price': round(float(p['price']), 2),
            'rating': round(float(p['rating']), 1), 'n_ratings': int(p['rating_number']),
            'pet': p['pet_type'], 'type': p['product_type'], 'image': f'/api/img/{pid}'}

def cards(products):
    pp.compact(products)          # registers them, so the agent and the cart know these products
    return [c for c in (card(p['parent_asin']) for p in products) if c]

def ids_in(text):
    return list(dict.fromkeys(re.findall(r'\bB0[A-Z0-9]{8}\b', text or '')))

def cart_of(user):
    items = [{**(card(i['product_id']) or {'id': i['product_id'], 'title': i['title'], 'image': ''}),
              'price': i['price'], 'quantity': i.get('quantity', 1)} for i in pp.CARTS.get(user, [])]
    return {'items': items, 'total': round(sum(i['price'] * i['quantity'] for i in items), 2)}

def cfg(user, thread, limit=24):
    return {'configurable': {'thread_id': f'{user}:{thread}', 'user_id': user}, 'recursion_limit': limit}

def busy_message(e):
    msg = str(e)
    if '429' in msg or 'rate' in msg.lower():
        return 'The free AI service is busy right now (rate limit). Please try again in a minute.'
    return f'Sorry, something went wrong: {msg[:160]}'


# ---------- the Part 4 agent ----------
def run_agent(user, thread, inp):
    info = {'route': None, 'tools': [], 'draft': None}
    c = cfg(user, thread)
    for update in pp.graph.stream(inp, c, stream_mode='updates'):
        for node, val in update.items():
            if node == '__interrupt__' or not val:
                continue
            if node == 'router':
                info['route'] = val.get('route')
            for m in val.get('messages', []):
                if isinstance(m, AIMessage) and node == 'agent':
                    if m.tool_calls:
                        info['tools'] += [tc['name'] for tc in m.tool_calls]
                    else:
                        info['draft'] = m.content
    state = pp.graph.get_state(c)
    if state.next and state.tasks and state.tasks[0].interrupts:
        return None, state.tasks[0].interrupts[0].value, info
    return state.values['messages'][-1].content, None, info

def agent_reply(user, answer, pending, info):
    return {'answer': answer, 'pending': pending, 'route': info['route'], 'tools': list(dict.fromkeys(info['tools'])),
            'checked': bool(answer and info['draft'] and info['draft'] != answer),
            'products': [c for c in (card(i) for i in ids_in(answer)) if c][:6], 'cart': cart_of(user)}

class ChatIn(BaseModel):
    user: str = 'guest'
    thread: str = 'main'
    text: str
    image_id: Optional[str] = None

@app.post('/api/chat')
def chat(body: ChatIn):
    return start_job(do_chat, body)

def do_chat(body: ChatIn):
    text = body.text + (f'\n[User uploaded a photo: {body.image_id}]' if body.image_id else '')
    try:
        with LOCK:
            answer, pending, info = run_agent(body.user, body.thread, {'messages': [HumanMessage(text)]})
    except Exception as e:
        return {'answer': busy_message(e), 'pending': None, 'route': None, 'tools': [], 'checked': False,
                'products': [], 'cart': cart_of(body.user), 'error': True}
    return agent_reply(body.user, answer, pending, info)

class ApproveIn(BaseModel):
    user: str = 'guest'
    thread: str = 'main'
    answer: str            # 'yes' or 'no'

@app.post('/api/approve')
def approve(body: ApproveIn):
    return start_job(do_approve, body)

def do_approve(body: ApproveIn):
    try:
        with LOCK:
            answer, pending, info = run_agent(body.user, body.thread, Command(resume=body.answer))
    except Exception as e:
        return {'answer': busy_message(e), 'pending': None, 'route': None, 'tools': [], 'checked': False,
                'products': [], 'cart': cart_of(body.user), 'error': True}
    return agent_reply(body.user, answer, pending, info)


# ---------- photos ----------
def read_image(file):
    try:
        return Image.open(io.BytesIO(file.file.read())).convert('RGB')
    except Exception:
        raise HTTPException(400, 'Please upload an image file (jpg or png).')

@app.post('/api/upload')
def upload(file: UploadFile = File(...)):
    """Store a photo for the agent (pet or product). The agent gets its id in the next chat message."""
    return {'image_id': pp.add_image(read_image(file))}

@app.post('/api/similar')
def similar(file: UploadFile = File(...), pet: str = ''):
    """Visual search: SigLIP 2 image embedding -> nearest catalog products in Zilliz."""
    vec = pp.embed_image(read_image(file), lora=False)[0].cpu().numpy()
    return {'products': cards(pp.search_dense(vec, k=12, pet_type=pet or None))}


# ---------- catalog ----------
@app.get('/api/meta')
def meta():
    return {'types': {pet: sorted(pp.catalog.loc[pp.catalog.pet_type == pet, 'product_type'].unique()) for pet in ['Cats', 'Dogs']},
            'n_products': int(len(CAT)), 'n_reviews': int(len(pp.reviews)), 'agent_model': pp.AGENT_MODEL}

# A few products are sold for cats AND dogs, but the seller's photo shows a dog. They are fine for cats,
# yet a dog photo in the cat section confuses people, so the cat section skips them (the dog section still shows them).
DOG_PHOTO_IN_CAT_SECTION = ['best friends by sheri']

@app.get('/api/products')
def products(q: str = '', pet: str = '', type: str = '', max_price: float = 0, k: int = 24):
    k = max(1, min(k, 48))
    if q.strip():
        hits = pp.search_hybrid(q, k=k, pet_type=pet or None, product_type=type or None, max_price=max_price or None)
    else:   # no query: popular products (rating weighted by number of ratings)
        d = pp.catalog.drop_duplicates('parent_asin')
        if pet: d = d[d.pet_type == pet]
        if type: d = d[d.product_type == type]
        if max_price: d = d[d.price <= max_price]
        d = d.assign(_s=d.rating * np.log10(d.rating_number + 10))
        hits = d.sort_values('_s', ascending=False).head(k).to_dict('records')
    if pet:
        hits = [h for h in hits if not da.wrong_animal(str(h['title']), pet)]
    if pet == 'Cats':   # products for both pets whose shop photo shows a dog: hide them in the cat section only
        hits = [h for h in hits if not any(w in str(h['title']).lower() for w in DOG_PHOTO_IN_CAT_SECTION)]
    return {'products': cards(hits)}

@app.get('/api/img/{pid}')
def img(pid: str):
    path = f'{IMG_DIR}/{pid}.jpg'
    if not re.fullmatch(r'B0[A-Z0-9]{8}', pid) or not os.path.exists(path):
        raise HTTPException(404)
    return FileResponse(path, headers={'Cache-Control': 'public, max-age=86400'})

@app.get('/api/reviews/{pid}')
def reviews(pid: str):
    r = pp.reviews[pp.reviews.parent_asin == pid].sort_values('helpful_vote', ascending=False).head(3)
    # html.unescape: some Amazon reviews contain HTML codes like &#34; instead of quotes
    return {'product': card(pid), 'reviews': [{'rating': int(x.rating), 'text': html.unescape(pp.clean_txt(x.text))[:400]} for x in r.itertuples()]}


# ---------- cart and pets ----------
class CartIn(BaseModel):
    user: str = 'guest'
    product_id: str

@app.get('/api/cart/{user}')
def get_cart(user: str):
    return cart_of(user)

@app.post('/api/cart/add')
def cart_add(body: CartIn):
    """Clicking 'Add to cart' in the shop is the user's own action, so no approval step is needed here."""
    c = card(body.product_id)
    if not c:
        raise HTTPException(404, 'Unknown product')
    pp.CARTS.setdefault(body.user, []).append({'product_id': c['id'], 'title': c['title'], 'price': c['price'],
                                               'quantity': 1, 'added_at': time.time()})
    return cart_of(body.user)

@app.post('/api/cart/remove')
def cart_remove(body: CartIn):
    items = pp.CARTS.get(body.user, [])
    for i, it in enumerate(items):
        if it['product_id'] == body.product_id:
            items.pop(i); break
    return cart_of(body.user)

@app.get('/api/pets/{user}')
def pets(user: str):
    return {'pets': pp.get_pets(user)}


# ---------- the Part 4b Deep Agent ----------
def run_kit(user, thread, inp):
    c = cfg(user, thread, limit=40)
    log = []
    for update in da.deep.stream(inp, c, stream_mode='updates'):
        for node, val in update.items():
            if node != '__interrupt__':
                log += [f'[{node}] {line}' for line in (val or {}).get('log', [])]
    return da.deep.get_state(c), log

class KitIn(BaseModel):
    user: str = 'guest'
    text: str

@app.post('/api/kit')
def kit(body: KitIn):
    return start_job(do_kit, body)

def do_kit(body: KitIn):
    kit_id, thread = uuid.uuid4().hex[:8], f'kit-{uuid.uuid4().hex[:6]}'
    KITS[kit_id] = (body.user, thread)
    try:
        with LOCK:
            st, log = run_kit(body.user, thread, {'request': body.text})
    except Exception as e:
        return {'error': busy_message(e)}
    v = st.values
    items = [{**(card(i['product_id']) or {}), 'need': i['need'], 'priority': i['priority'], 'reason': i['reason'],
              'price': i['price']} for i in v.get('cart', [])]
    return {'kit_id': kit_id, 'log': log, 'items': items, 'budget': v.get('budget'),
            'total': round(sum(i['price'] for i in items), 2), 'pet': v.get('pet'),
            'notes': v.get('notes', []), 'waiting': bool(st.next),
            'flagged': [i for i in v.get('critique', {}).get('bad_product_ids', []) if i in {x['id'] for x in items if 'id' in x}]}

class KitApproveIn(BaseModel):
    kit_id: str
    remove: list[str] = []
    approve: bool = True

@app.post('/api/kit/approve')
def kit_approve(body: KitApproveIn):
    if body.kit_id not in KITS:
        raise HTTPException(404, 'Unknown kit')
    return start_job(do_kit_approve, body)

def do_kit_approve(body: KitApproveIn):
    user, thread = KITS[body.kit_id]
    answer = ('remove ' + ' '.join(body.remove)) if (body.approve and body.remove) else ('yes' if body.approve else 'no')
    try:
        with LOCK:
            st, log = run_kit(user, thread, Command(resume=answer))
    except Exception as e:
        return {'error': busy_message(e)}
    return {'report': st.values.get('answer', ''), 'log': log, 'cart': cart_of(user)}


# ---------- the shop page ----------
@app.get('/')
def index():
    return FileResponse(f'{APP_DIR}/static/index.html', headers={'Cache-Control': 'no-cache'})
