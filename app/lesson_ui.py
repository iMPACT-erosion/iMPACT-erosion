"""Shared lesson structure. Keep examples and scientific calculations in each lesson."""
import streamlit as st
from ui import apply_theme, render_checkpoint


def lesson_header(lesson, title, question, context, steps, icon):
    """Call first on a page. Supply four short verbs that also fit narrow screens."""
    st.set_page_config(page_title=f"{lesson} · {title}", page_icon=icon, layout="wide",
                       initial_sidebar_state="collapsed")
    apply_theme()
    st.markdown("&nbsp;")
    st.markdown(f"**:green[iMPACT-{lesson}]**　 /　 {context}")
    st.title(title, anchor=False)
    st.write(question)
    return st.tabs([f"{i} · {step}" for i, step in enumerate(steps, 1)])


def predict(question, options, correct, reason, key):
    """Ask before revealing. An incorrect answer gets a specific hint and another try."""
    answer = st.radio(question, list(options), index=None, key=key)
    if answer is None:
        return None
    if answer == correct:
        st.success(reason)
        return True
    st.warning(options[answer])
    return False


def finish(lesson, next_page, next_label):
    """Use the same reasoning check as the notebook, then offer onward navigation."""
    st.divider()
    render_checkpoint(lesson)
    st.page_link(next_page, label=next_label)
    st.page_link("Home.py", label="Back to all lessons")
