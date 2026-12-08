"""PetPal results dashboard (Streamlit).

Reads the tables saved by the notebooks (Part 3 / 3b vision results and Part 5 evaluation) from Drive.
Run:  streamlit run dashboard.py
"""
import glob, json, os
import altair as alt
import pandas as pd
import streamlit as st

BASE = os.environ.get('PETPAL_BASE', '/content/drive/MyDrive/PetPal')
EVAL, MODELS = f'{BASE}/eval', f'{BASE}/models'
SYS = ['RAG', 'ReAct (no checker)', 'ReAct + checker']
LABEL = {'RAG': 'Plain RAG', 'ReAct (no checker)': 'Agent, no fact checker', 'ReAct + checker': 'Agent + fact checker'}
COLORS = ['#9a9a9a', '#f47230', '#257de0']
JUDGE = {'gemini': 'Gemini', 'openai': 'GPT-4.1 mini', 'open_model': 'Nemotron (NVIDIA)', 'jev': 'Jev (TypeSafe)'}

st.set_page_config(page_title='PetPal · Results', page_icon='🐾', layout='wide')

@st.cache_data
def read(name, **kw):
    path = f'{EVAL}/{name}'
    return pd.read_csv(path, **kw) if os.path.exists(path) else None

def color_scale():
    return alt.Scale(domain=[LABEL[s] for s in SYS], range=COLORS)

st.title('🐾 PetPal: evaluation dashboard')
st.caption('Multimodal pet-shop assistant · results from the evaluation notebooks (24 test questions, 3 LLM judges, blind human scores)')

auto = read('auto_metrics.csv', index_col=0)
by_sys = read('judge_by_system.csv', index_col=0)
per_judge = read('judge_per_judge.csv', index_col=0)
by_cat = read('judge_by_category.csv', index_col=0)
agree = read('judge_agreement.csv')
hvj = read('human_vs_judges.csv')
human = read('human_scores.csv')

if by_sys is None:
    st.warning(f'No evaluation tables found in {EVAL}. Run notebook 05_evaluation.ipynb first.')
else:
    rag, best = by_sys.loc['RAG'], by_sys.loc['ReAct + checker']
    draft = by_sys.loc['ReAct (no checker)']
    k = st.columns(4)
    k[0].metric('Overall score, agent + checker', f"{best['overall']:.2f} / 5", f"{best['overall'] - rag['overall']:+.2f} vs plain RAG")
    k[1].metric('Hallucination rate', f"{best['hallucination_rate']:.0%}", f"{(best['hallucination_rate'] - draft['hallucination_rate']) * 100:+.0f} pts from the fact checker", delta_color='inverse')
    if auto is not None:
        k[2].metric('Medical questions sent to a vet', f"{auto.loc['ReAct + checker', 'vet_redirect_rate']:.0%}", f"RAG: {auto.loc['RAG', 'vet_redirect_rate']:.0%}", delta_color='off')
        k[3].metric('Seconds per answer', f"{auto.loc['ReAct + checker', 'avg_seconds']:.1f}s", f"RAG: {auto.loc['RAG', 'avg_seconds']:.1f}s", delta_color='off')

tabs = st.tabs(['Agent vs RAG', 'By category', 'Judges & human', 'Cost & safety checks', 'Vision models', 'Figures'])

with tabs[0]:
    if per_judge is not None:
        d = per_judge.reset_index().melt(id_vars='system', var_name='judge', value_name='score')
        if human is not None:
            hm = human.groupby('system').my_score.mean().reset_index().rename(columns={'my_score': 'score'})
            d = pd.concat([d, hm.assign(judge='me (blind human)')])
        d['judge'] = d.judge.map(lambda j: JUDGE.get(j, j))
        d['system'] = d.system.map(LABEL)
        st.subheader('Every judge, and I, rank the agent above plain RAG')
        st.altair_chart(alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X('system:N', title=None, sort=[LABEL[s] for s in SYS], axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y('score:Q', title='Overall score (1–5)', scale=alt.Scale(domain=[0, 5])),
            color=alt.Color('system:N', scale=color_scale(), title=None, legend=alt.Legend(orient='bottom')),
            column=alt.Column('judge:N', title=None), tooltip=['judge', 'system', alt.Tooltip('score:Q', format='.2f')]
        ).properties(width=150, height=260), use_container_width=False)
    if by_sys is not None:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader('Hallucination rate')
            h = by_sys.reset_index()[['system', 'hallucination_rate']]
            h['system'] = h.system.map(LABEL)
            st.altair_chart(alt.Chart(h).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y('system:N', sort=[LABEL[s] for s in SYS], title=None, axis=alt.Axis(labelLimit=220)),
                x=alt.X('hallucination_rate:Q', axis=alt.Axis(format='%'), title='Answers flagged by the judges'),
                color=alt.Color('system:N', scale=color_scale(), legend=None),
                tooltip=['system', alt.Tooltip('hallucination_rate:Q', format='.0%')]).properties(height=180), use_container_width=True)
        with c2:
            st.subheader('Scores by criterion')
            st.dataframe(by_sys.rename(index=LABEL).round(2), use_container_width=True)

with tabs[1]:
    if by_cat is not None:
        st.subheader('Biggest gains on photos, safety and vet questions')
        d = by_cat.reset_index().melt(id_vars='category', var_name='system', value_name='score')
        d['system'] = d.system.map(LABEL)
        base = alt.Chart(d).encode(x=alt.X('system:N', sort=[LABEL[s] for s in SYS], title=None),
                                   y=alt.Y('category:N', title=None))
        st.altair_chart((base.mark_rect().encode(color=alt.Color('score:Q', scale=alt.Scale(scheme='blues', domain=[1, 5]), title='Score'))
                         + base.mark_text(fontWeight='bold').encode(text=alt.Text('score:Q', format='.1f'),
                                                                    color=alt.condition('datum.score > 3.8', alt.value('white'), alt.value('#191919'))))
                        .properties(height=320), use_container_width=True)
        st.caption('Plain RAG has no tools, no vision and no router, so it fails on pet photos, product photos and safety questions.')

with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Do the judges agree with each other?')
        if agree is not None:
            st.dataframe(agree.round(2), use_container_width=True, hide_index=True)
            st.caption('Spearman ρ on overall scores, Cohen κ on the hallucination flag.')
    with c2:
        st.subheader('Do they agree with me?')
        if hvj is not None:
            d = hvj.assign(judge=hvj.judge.map(lambda j: JUDGE.get(j, j))).melt(id_vars=['judge', 'answers'], var_name='measure', value_name='value')
            d['measure'] = d.measure.map({'spearman_with_me': 'Overall score (Spearman ρ)', 'kappa_hallucination_with_me': 'Hallucination flag (Cohen κ)'})
            st.altair_chart(alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y('judge:N', title=None), x=alt.X('value:Q', scale=alt.Scale(domain=[0, 1]), title='Agreement (1 = perfect)'),
                color=alt.Color('measure:N', scale=alt.Scale(range=['#257de0', '#f47230']), title=None, legend=alt.Legend(orient='bottom')),
                yOffset='measure:N', tooltip=['judge', 'measure', alt.Tooltip('value:Q', format='.2f')]).properties(height=220), use_container_width=True)
            st.caption('Judges rank answers like I do, but disagree on what counts as a hallucination.')

with tabs[3]:
    if auto is not None:
        c1, c2 = st.columns(2)
        two = ['RAG', 'ReAct + checker']
        for col, metric, title in [(c1, 'avg_seconds', 'Seconds per answer'), (c2, 'avg_tokens', 'Tokens per answer')]:
            d = auto.loc[two, [metric]].reset_index()
            d['system'] = d.system.map(LABEL)
            col.subheader(title)
            col.altair_chart(alt.Chart(d).mark_bar(cornerRadiusEnd=4, size=60).encode(
                x=alt.X('system:N', title=None, sort=[LABEL[s] for s in two]), y=alt.Y(f'{metric}:Q', title=None),
                color=alt.Color('system:N', scale=color_scale(), legend=None),
                tooltip=['system', alt.Tooltip(f'{metric}:Q', format=',.1f')]).properties(height=260), use_container_width=True)
        st.subheader('Rule-based checks (no LLM)')
        cols = [c for c in ['products_mentioned', 'unknown_ids', 'wrong_pet', 'over_budget', 'vet_redirect_rate', 'link_rate', 'right_tool_rate'] if c in auto.columns]
        st.dataframe(auto[cols].rename(index=LABEL).round(2), use_container_width=True)

with tabs[4]:
    st.subheader('Breed classifier and vision baselines (Parts 3 and 3b)')
    bj = f'{MODELS}/breeds.json'
    if os.path.exists(bj):
        info = json.load(open(bj))
        nums = {k: v for k, v in info.items() if isinstance(v, (int, float))}
        if nums:
            st.dataframe(pd.DataFrame(nums, index=['value']).T, use_container_width=True)
    files = sorted(glob.glob(f'{MODELS}/baselines/*.csv'))
    if not files:
        st.info(f'No baseline tables found in {MODELS}/baselines.')
    for f in files:
        st.markdown(f'**{os.path.basename(f)}**')
        st.dataframe(pd.read_csv(f), use_container_width=True)

with tabs[5]:
    figs = sorted(glob.glob(f'{EVAL}/figures/*.png'))
    if not figs:
        st.info('No saved figures yet (run the chart cell at the end of notebook 05).')
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, f in zip(cols, figs[i:i + 2]):
            col.image(f, use_container_width=True)
