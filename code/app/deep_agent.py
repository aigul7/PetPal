"""PetPal Deep Agent ("get me everything for my new pet").
Same code as notebook 04b_deep_agent.ipynb (sections 2-9), packaged as a module for the web app.
Planner -> parallel shopper/safety sub-agents (Send) -> budget optimizer -> critic (one reflection round)
-> human approval (interrupt) -> report built by code."""
import petpal_core as pp

import operator, json, re, time, math, difflib
from typing import TypedDict, Annotated, Literal
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send, interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

PLANNER_LLM = ChatGroq(model=pp.AGENT_MODEL, temperature=0.2, max_retries=3, timeout=60)
WORKER_LLM = ChatGroq(model=pp.ROUTER_MODEL, temperature=0, max_retries=3, timeout=60)

def structured(llm, schema, msgs):
    """Structured output with a fallback, because some Groq models only support one of the two methods."""
    try:
        return llm.with_structured_output(schema, method='json_schema').invoke(msgs)
    except Exception:
        return llm.with_structured_output(schema).invoke(msgs)

def merge_files(a, b):
    return {**(a or {}), **(b or {})}

class DeepState(TypedDict, total=False):
    request: str
    pet: dict
    budget: float
    plan: Annotated[list, operator.add]       # to-do list (new tasks are appended on a second round)
    findings: Annotated[list, operator.add]   # one result per shopper sub-agent
    files: Annotated[dict, merge_files]       # virtual file system: name -> text
    cart: list
    notes: list          # notes from the optimizer and the final review
    assumptions: list    # what intake assumed (e.g. a default budget)
    critique: dict
    rounds: int
    excluded: Annotated[list, operator.add]   # product ids the critic rejected
    log: Annotated[list, operator.add]
    answer: str

def user_of(config):
    return config['configurable'].get('user_id', 'guest')

# Health Supplies (dewormers, supplements, medicines) are left out on purpose: like the Part 4 agent,
# PetPal doesn't recommend medical products, the vet decides those
TYPES_BY_PET = {pet: sorted(t for t in pp.catalog.loc[pp.catalog.pet_type == pet, 'product_type'].unique() if t != 'Health Supplies')
                for pet in ['Cats', 'Dogs']}


class PetBrief(BaseModel):
    species: Literal['Cats', 'Dogs']
    pet_name: str = Field('', description="The pet's name if the owner says it, else empty")
    life_stage: Literal['kitten or puppy', 'adult', 'senior', 'unknown'] = Field(
        'unknown', description="'kitten or puppy' for any pet under 1 year old (e.g. an 8-week-old puppy)")
    age: str = ''
    breed: str = Field('', description='breed if stated, with its size, e.g. "Golden Retriever (large breed)"')
    lifestyle: str = Field('', description='e.g. indoor, apartment, active, long-haired; empty if not said')
    budget: float = Field(0, description='Total budget in USD, 0 if not said')
    special_needs: str = ''

def intake(state: DeepState, config: RunnableConfig):
    text = state['request']
    try:
        b = structured(WORKER_LLM, PetBrief, [SystemMessage('Extract a brief about the new pet and the shopping budget from the message. Only use facts that are stated.'),
                                              HumanMessage(text)])
        pet = b.model_dump()
    except Exception as e:   # simple rules if the LLM call fails
        money = re.search(r'\$\s?(\d+)', text)
        pet = {'species': 'Dogs' if re.search(r'dog|pupp', text, re.I) else 'Cats', 'pet_name': '', 'life_stage': 'unknown',
               'age': '', 'lifestyle': '', 'budget': float(money.group(1)) if money else 0, 'special_needs': ''}
    notes = []
    budget = float(pet.pop('budget') or 0)
    if budget <= 0:
        budget = 100.0
        notes.append('No budget was given, so I assumed $100.')
    young = 'kitten' if pet['species'] == 'Cats' else 'puppy'
    name = pet['pet_name'] or ('new ' + young if pet['life_stage'] == 'kitten or puppy' else 'new pet')
    pp.upsert_pet(user_of(config), name.lower(), {'species': pet['species'][:-1].lower(), 'age': pet['age'] or pet['life_stage'],
                                                  'budget': f'${budget:.0f}', 'notes': '; '.join(x for x in [pet['lifestyle'], pet['special_needs']] if x)})
    return {'pet': pet, 'budget': budget, 'assumptions': notes, 'notes': [], 'rounds': 0,
            'log': [f"{pet['species']} | {pet['life_stage']} | budget ${budget:.0f} | saved to memory as '{name.lower()}'"]}


class Task(BaseModel):
    need: str = Field(description='What the pet needs, e.g. "litter box"')
    product_type: str = Field(description='One of the allowed product types')
    query: str = Field(description='Short search query for the catalog, e.g. "covered litter box for kitten"')
    priority: Literal['must', 'nice']
    budget_share: float = Field(ge=0, le=1, description='Share of the budget for this task')

class Plan(BaseModel):
    tasks: list[Task]
    safety_question: str = Field(description='A SHORT web search query (3-6 words) about home safety for this new pet, e.g. "kitten proofing home hazards"')

PLANNER_PROMPT = """You are the planner of a pet-shop Deep Agent. Make a shopping to-do list for a new pet.
Rules:
- 4 to 6 tasks, one per need, most important first. Use 'must' for essentials and 'nice' for extras.
- product_type MUST be one of: {types}
- budget_share values must add up to about 1 and fit what the item usually costs.
- Fit the pet: life stage, lifestyle and special needs (size too: a beagle is a medium dog).
- Never plan medicines, supplements or treats "for joints" or other health problems: the vet decides those.
{extra}"""

def fix_type(t, allowed):
    if t in allowed:
        return t
    close = difflib.get_close_matches(t, allowed, n=1, cutoff=0.3)
    return close[0] if close else ''

def planner(state: DeepState):
    pet, allowed = state['pet'], TYPES_BY_PET[state['pet']['species']]
    rnd = state.get('rounds', 0)
    bad = set(state.get('excluded', []))
    spent = sum(i['price'] for i in state.get('cart', []) if i['product_id'] not in bad)
    left = state['budget'] - spent if rnd else state['budget']
    extra = ''
    if rnd:
        c = state['critique']
        replace = [i['need'] for i in state['cart'] if i['product_id'] in bad]
        extra = (f"This is round 2. Plan ONE task for each of these and nothing else. Missing essentials: {c['missing_needs']}. "
                 f"Items to REPLACE because the reviewer rejected them: {replace}. "
                 f"Reviewer notes (only to avoid the same mistakes): {c['issues']}. Priority 'must'. Money left: ${left:.2f}.")
    if 'Food' not in allowed:   # e.g. our dog catalog has no food category
        extra += ' This shop sells NO food for this pet: do not plan food (bowls are fine).'
    plan = structured(PLANNER_LLM, Plan, [SystemMessage(PLANNER_PROMPT.format(types=', '.join(allowed), extra=extra)),
                                          HumanMessage(f"Owner's request: {state['request']}\nBrief: {json.dumps(pet)}\nBudget: ${left:.2f}")])
    n_fix = len(state['critique']['missing_needs']) + len(bad) if rnd else 0
    tasks = plan.tasks[:6] if not rnd else plan.tasks[:max(1, min(n_fix, 3))]   # code enforces "only the problems"
    total_share = sum(t.budget_share for t in tasks) or 1
    start = len(state.get('plan', []))
    new = [{'id': f't{start + i + 1}', 'need': t.need, 'product_type': fix_type(t.product_type, allowed), 'query': t.query,
            'priority': t.priority, 'budget': round(left * t.budget_share / total_share, 2)} for i, t in enumerate(tasks)]
    all_tasks = state.get('plan', []) + new
    todo = '# To-do\n' + '\n'.join(f"- [ ] {t['id']} {t['need']} ({t['priority']}, about ${t['budget']:.0f}) → {t['product_type'] or 'any type'}" for t in all_tasks)
    upd = {'plan': new, 'files': {'todo.md': todo},
           'log': [f"round {rnd + 1}: {len(new)} tasks → " + ', '.join(f"{t['need']} (${t['budget']:.0f})" for t in new)]}
    if not rnd:
        upd['files']['safety_question.txt'] = plan.safety_question
    return upd


class Pick(BaseModel):
    product_id: str
    reason: str = Field(description='One sentence, based on the reviews and the product data')

def score(p):   # rating weighted by how many people rated it
    return p['rating'] * math.log10(p['rating_number'] + 10)

def wrong_animal(title, species):
    # some products are listed under both pets; skip a title that names only the other animal
    t = title.lower()
    other, mine = ('cat', 'dog') if species == 'Dogs' else ('dog', 'cat')
    return re.search(rf'\b{other}s?\b', t) and not re.search(rf'\b{mine}s?\b|\bpets?\b', t)

def find_products(task, pet):
    cap = max(task['budget'] * 1.5, 8)
    tries = [dict(product_type=task['product_type'] or None, max_price=cap), dict(max_price=cap), dict(max_price=cap * 2)]
    for f in tries:
        hits = [h for h in pp.search_hybrid(task['query'], k=10, pet_type=pet['species'], **f) if not wrong_animal(h['title'], pet['species'])]
        if hits:
            return hits[:8]
    return []

def shopper(payload):
    task, pet = payload['task'], payload['pet']
    t0 = time.time()
    hits = [h for h in find_products(task, pet) if h['parent_asin'] not in payload.get('excluded', [])]
    if not hits:
        return {'findings': [{'task': task, 'product': None, 'reason': 'nothing found', 'alternatives': []}],
                'log': [f"{task['id']} {task['need']}: nothing found"]}
    pp.compact(hits)   # register the products (for the cart and the UI)
    top = hits[:4]
    revs = json.loads(pp.get_reviews.invoke({'product_ids': ','.join(p['parent_asin'] for p in top[:3]), 'max_reviews': 2}))
    for r in revs:
        r.pop('avg_rating_of_shown', None)   # the average of only 2 reviews made the model claim a 5.0 rating
    options = [{'id': p['parent_asin'], 'title': p['title'][:80], 'price': round(p['price'], 2), 'rating': round(p['rating'], 1),
                'n_ratings': p['rating_number']} for p in top]
    try:
        pick = structured(WORKER_LLM, Pick, [SystemMessage(f"You are a shopping sub-agent. Task: {task['need']} for a {pet['life_stage']} "
                                                           f"{pet['species'][:-1].lower()} ({pet['lifestyle']} {pet['special_needs']}). Target price about "
                                                           f"${task['budget']:.0f}. Pick ONE product id from OPTIONS. Prefer good reviews and value. "
                                                           f"If you mention a rating, use the 'rating' field from OPTIONS."),
                                             HumanMessage(f'OPTIONS: {json.dumps(options)}\nREVIEWS: {json.dumps(revs)[:2500]}')])
        chosen = next((p for p in top if p['parent_asin'] == pick.product_id), None)
        reason = pick.reason
    except Exception:
        chosen, reason = None, ''
    if chosen is None:                      # guardrail: never trust an id that wasn't in the results
        chosen = max(top, key=score)
        reason = reason or f"Best rated option ({chosen['rating']:.1f}★ from {chosen['rating_number']} ratings)."
    alts = sorted([p for p in hits if p['parent_asin'] != chosen['parent_asin']], key=lambda p: p['price'])[:3]
    note = (f"# {task['id']} {task['need']}\nQuery: {task['query']}\nCandidates: " +
            ', '.join(f"{o['id']} ${o['price']}" for o in options) + f"\nPicked: {chosen['parent_asin']} – {reason}")
    return {'findings': [{'task': task, 'product': chosen, 'reason': reason, 'alternatives': alts}],
            'files': {f"shopper_{task['id']}.md": note},
            'log': [f"{task['id']} {task['need']}: {chosen['title'][:45]}… ${chosen['price']:.2f} ({time.time() - t0:.1f}s)"]}

def safety(state: DeepState):
    q = state['files'].get('safety_question.txt') or f"home safety for a new {state['pet']['species'][:-1].lower()}"
    raw = json.loads(pp.web_search.invoke(q)).get('results', [])
    if not raw:   # long or very specific queries often find nothing on the trusted sites: try a simple one
        young = {'Cats': 'kitten', 'Dogs': 'puppy'}[state['pet']['species']] if state['pet']['life_stage'] == 'kitten or puppy' else state['pet']['species'][:-1].lower()
        q = f'{young} proofing home safety hazards'
        raw = json.loads(pp.web_search.invoke(q)).get('results', [])
    if not raw:
        return {'files': {'safety.md': 'No trusted results found.'}, 'log': ['no trusted results']}
    prompt = ('Write 3 short safety tips for a new pet owner, based ONLY on these search results. '
              'End each tip with its source link in brackets. No other text.\n' + json.dumps(raw))
    try:
        tips = pp.gemini_call(prompt).text.strip()
    except Exception:
        tips = '\n'.join(f"- {r['snippet']} ({r['link']})" for r in raw[:3])
    return {'files': {'safety.md': tips}, 'log': [f'{len(raw)} trusted results for: {q}']}

def fan_out(state: DeepState):
    done = {f['task']['id'] for f in state.get('findings', [])}
    sends = [Send('shopper', {'task': t, 'pet': state['pet'], 'excluded': state.get('excluded', [])}) for t in state['plan'] if t['id'] not in done]
    if 'safety.md' not in state.get('files', {}):
        sends.append(Send('safety', state))
    return sends or 'optimize'


def optimize(state: DeepState):
    budget = state['budget']
    order = sorted(state['findings'], key=lambda f: (f['task']['priority'] != 'must', int(f['task']['id'][1:])))
    chosen, notes = {}, []           # task id -> product
    spent = lambda: sum(p['price'] for p in chosen.values())
    by_id = {f['task']['id']: f for f in order}
    bad = set(state.get('excluded', []))
    for f in order:
        tid, need = f['task']['id'], f['task']['need']
        if f['product'] is None:
            notes.append(f"Couldn't find a product for **{need}**."); continue
        if f['product']['parent_asin'] in bad:
            notes.append(f"Replaced the first pick for **{need}** after the reviewer rejected it."); continue
        options = [f['product']] + [a for a in f['alternatives'] if a['parent_asin'] not in bad]
        pick = next((o for o in options if spent() + o['price'] <= budget), None)
        if pick is None and f['task']['priority'] == 'must':
            # a must item doesn't fit: downgrade items already in the cart to their cheapest option, most expensive first
            for other in sorted(chosen, key=lambda t: -chosen[t]['price']):
                cheaper = min([by_id[other]['product']] + [a for a in by_id[other]['alternatives'] if a['parent_asin'] not in bad], key=lambda p: p['price'])
                if cheaper['price'] < chosen[other]['price']:
                    chosen[other] = cheaper
                    notes.append(f"Swapped **{by_id[other]['task']['need']}** to a cheaper option to make room for **{need}**.")
                pick = next((o for o in options if spent() + o['price'] <= budget), None)
                if pick:
                    break
        if pick is None:
            notes.append(f"Dropped **{need}** ({f['task']['priority']}): it didn't fit in the budget."); continue
        if pick['parent_asin'] != f['product']['parent_asin']:
            notes.append(f"Swapped **{need}** to a cheaper option to stay in budget.")
        chosen[tid] = pick
    cart = []
    for tid, p in chosen.items():
        f = by_id[tid]
        cart.append({'task_id': tid, 'need': f['task']['need'], 'priority': f['task']['priority'],
                     'product_id': p['parent_asin'], 'title': p['title'], 'price': round(p['price'], 2),
                     'rating': p['rating'], 'n_ratings': p['rating_number'],
                     'reason': f['reason'] if p['parent_asin'] == f['product']['parent_asin'] else 'Cheaper alternative from the same search.'})
    total = sum(c['price'] for c in cart)
    table = '| need | product | price |\n|---|---|---|\n' + '\n'.join(f"| {c['need']} | {c['product_id']} {c['title'][:50]} | ${c['price']:.2f} |" for c in cart)
    return {'cart': cart, 'notes': notes,
            'files': {'cart.md': f'{table}\n\nTotal ${total:.2f} of ${budget:.2f}'},
            'log': [f'{len(cart)} items, total ${total:.2f} of ${budget:.2f}' + (f' | {len(notes)} notes' if notes else '')]}


class Critique(BaseModel):
    ok: bool
    issues: list[str] = Field(default_factory=list)
    missing_needs: list[str] = Field(default_factory=list, description='Essential needs not covered by the cart, empty if none')
    bad_product_ids: list[str] = Field(default_factory=list, description='Ids of cart items that are clearly unsuitable (wrong animal, wrong size, unsafe), empty if none')

def critic(state: DeepState):
    total = sum(c['price'] for c in state['cart'])
    prompt = (f"You review a shopping cart made by an AI for a NEW pet.\nRequest: {state['request']}\nBrief: {json.dumps(state['pet'])}\n"
              f"Budget: ${state['budget']:.2f} | cart total: ${total:.2f}\nCart: {json.dumps([{k: c[k] for k in ('product_id', 'need', 'title', 'price')} for c in state['cart']])}\n"
              f"Notes: {state.get('notes')}\nThe shop only sells these product types: {TYPES_BY_PET[state['pet']['species']]}{' (no food for this pet, so never list food as missing)' if 'Food' not in TYPES_BY_PET[state['pet']['species']] else ''}.\n"
              "Check: wrong species or life stage, anything unsafe, over budget. List missing_needs ONLY for true essentials a new owner "
              "needs on day one that the shop sells. Nice extras are not missing needs. Put the id of any clearly unsuitable item (wrong animal, wrong size, unsafe) in bad_product_ids. Return JSON.")
    try:
        r = pp.gemini_call(prompt, config={'response_mime_type': 'application/json', 'response_schema': Critique})
        c = r.parsed if isinstance(r.parsed, Critique) else Critique.model_validate_json(r.text)
    except Exception:
        c = structured(pp.check_llm, Critique, [HumanMessage(prompt)])
    rnd = state.get('rounds', 0)
    bad = [i for i in c.bad_product_ids if i in {x['product_id'] for x in state['cart']}]   # only real cart ids
    upd = {'critique': {**c.model_dump(), 'bad_product_ids': bad},
           'log': [f"ok={c.ok} | issues={c.issues[:2]} | missing={c.missing_needs} | reject={bad}"]}
    if rnd == 0 and (bad or (c.missing_needs and state['budget'] - total >= 5)):
        upd['rounds'] = 1
        upd['excluded'] = bad
    elif bad:   # no rounds left: keep the items but flag them; the approval screen shows them unchecked, the user decides
        upd['notes'] = state.get('notes', []) + [f"The reviewer flagged **{x['need']}** ({x['product_id']}): it is unchecked, add it back only if you want it."
                                                 for x in state['cart'] if x['product_id'] in bad]
    return upd


YES = ('y', 'yes', 'ok', 'sure', 'approve')

def approve(state: DeepState, config: RunnableConfig):
    cart = state['cart']
    total = sum(c['price'] for c in cart)
    lines = '\n'.join(f"  {c['product_id']}  ${c['price']:>6.2f}  {c['need']}: {c['title'][:55]}" for c in cart)
    answer = str(interrupt({'question': f"Proposed cart (${total:.2f} of ${state['budget']:.2f}):\n{lines}\n"
                                        "Add these to your cart? Answer yes / no / remove <product id>"})).strip()
    removed_notes = []
    if answer.lower().startswith('remove'):
        drop = set(re.findall(r'B0[A-Z0-9]{8}', answer.upper()))
        final = [c for c in cart if c['product_id'] not in drop]
        msg = f'removed {len(cart) - len(final)} item(s), added the rest'
        removed_notes = [f"You removed **{c['need']}** ({c['product_id']})." for c in cart if c['product_id'] in drop]
    elif answer.lower() in YES:
        final, msg = cart, 'approved'
    else:
        final, msg = [], 'nothing added (user said no)'
    store = pp.CARTS.setdefault(user_of(config), [])
    for c in final:
        store.append({'product_id': c['product_id'], 'title': c['title'], 'price': c['price'], 'quantity': 1, 'added_at': time.time()})
    return {'cart': final, 'log': [msg], 'notes': state.get('notes', []) + removed_notes}

def report(state: DeepState):
    pet, cart, files = state['pet'], state['cart'], state.get('files', {})
    total = sum(c['price'] for c in cart)
    bought = {c['task_id'] for c in cart}
    todo = '\n'.join(f"- {'✅' if t['id'] in bought else '⬜'} {t['need']} ({t['priority']})" for t in state['plan'])
    cell = lambda t: str(t).replace('|', '–')   # a '|' inside a product title would break the table
    rows = '\n'.join(f"| {cell(c['need'])} | {cell(c['title'][:60])} (`{c['product_id']}`) | ${c['price']:.2f} | {c['rating']:.1f}★ ({c['n_ratings']}) | {cell(c['reason'])} |" for c in cart)
    animal = pet['species'][:-1].lower()
    who = {'kitten or puppy': 'kitten' if animal == 'cat' else 'puppy', 'adult': f'adult {animal}',
           'senior': f'senior {animal}'}.get(pet['life_stage'], animal)
    parts = [f"## Your shopping list for a new {who}",
             f"**Total: ${total:.2f}** of your ${state['budget']:.2f} budget.\n",
             '| Need | Product | Price | Rating | Why |\n|---|---|---|---|---|\n' + rows if cart else '_Nothing was added to the cart._',
             '\n**To-do list**\n' + todo]
    kept = {c['product_id'] for c in cart}
    def still_relevant(issue):   # hide reviewer notes that only talk about items the user removed
        ids = set(re.findall(r'B0[A-Z0-9]{8}', issue))
        return not ids or len(ids & kept) > 1 or not (ids - kept)
    notes = state.get('assumptions', []) + state.get('notes', []) + [f'Reviewer: {i}' for i in state.get('critique', {}).get('issues', []) if still_relevant(i)]
    if notes:
        parts.append('\n**Notes**\n' + '\n'.join(f'- {n}' for n in notes))
    if files.get('safety.md'):
        parts.append('\n**Safety tips for the first days**\n' + files['safety.md'])
    parts.append('\n_Vaccines, deworming, supplements and medicines: please ask your vet. PetPal does not recommend medical products._')
    return {'answer': '\n'.join(parts)}


def after_critic(state: DeepState):
    c = state['critique']
    left = state['budget'] - sum(i['price'] for i in state['cart'])
    if state.get('rounds', 0) == 1 and (c.get('bad_product_ids') or (c['missing_needs'] and left >= 5)) and not state.get('files', {}).get('round2.txt'):
        return 'planner'
    return 'approve'

def planner_node(state: DeepState):
    upd = planner(state)
    if state.get('rounds', 0) == 1:
        upd['files'] = {**upd.get('files', {}), 'round2.txt': 'second planning round done'}
    return upd

g = StateGraph(DeepState)
for name, fn in [('intake', intake), ('planner', planner_node), ('shopper', shopper), ('safety', safety),
                 ('optimize', optimize), ('critic', critic), ('approve', approve), ('report', report)]:
    g.add_node(name, fn)
g.add_edge(START, 'intake')
g.add_edge('intake', 'planner')
g.add_conditional_edges('planner', fan_out, ['shopper', 'safety', 'optimize'])
g.add_edge('shopper', 'optimize')
g.add_edge('safety', 'optimize')
g.add_edge('optimize', 'critic')
g.add_conditional_edges('critic', after_critic, ['planner', 'approve'])
g.add_edge('approve', 'report')
g.add_edge('report', END)
deep = g.compile(checkpointer=InMemorySaver())
