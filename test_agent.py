"""Offline tests: real LangGraph + ToolNode + InMemoryStore; scripted model plans.
These do NOT validate a live OpenAI call or hosted Supabase persistence.
"""
from datetime import date
from uuid import uuid4
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from agent import make_graph, ask, clear_store, TurnPlan, RestrictionChange, DinnerChange, all_items
from scenarios import SCENARIOS, run_case, tool_result

def plan(n):
    common = {"intent": "recommend"}
    if n == 1:
        return TurnPlan(**common, max_minutes=20, restrictions=[
            RestrictionChange(action="add",kind="allergy",person="Adam",ingredient="nuts",evidence="Adam is allergic to nuts"),
            RestrictionChange(action="add",kind="dislike",person="Tom",ingredient="mushrooms",evidence="Tom can't stand mushrooms")])
    if n == 2:
        return TurnPlan(**common,max_minutes=10,dinners=[DinnerChange(action="record",dish="Tomato Pasta",days_ago=1,evidence="We made the tomato pasta last night")])
    if n == 3:
        return TurnPlan(**common,max_minutes=10,dinners=[DinnerChange(action="record",dish="Pizza",days_ago=1,evidence="we ordered pizza last night")])
    if n == 4:
        return TurnPlan(**common,max_minutes=20,guest_exclusions=["meat","fish","eggs","dairy"])
    if n == 5:
        return TurnPlan(**common,max_minutes=20,dinners=[DinnerChange(action="record",dish="stir-fry",days_ago=1,evidence="We made the stir-fry yesterday")])
    if n == 6:
        return TurnPlan(**common,max_minutes=15,restrictions=[RestrictionChange(action="remove",kind="allergy",person="Adam",ingredient="nuts",evidence="the doctor says Adam is no longer allergic to nuts")])
    if n == 7:
        return TurnPlan(intent="history",previous_calendar_week=True)
    return TurnPlan(intent="memory")

def scripted(messages):
    source = messages[-1].content
    return plan(next(i for i,_,_,message in SCENARIOS if message == source))

def test_all_eight(capsys):
    store = InMemoryStore()
    graph = make_graph(store, InMemorySaver(), interpreter=scripted)
    for n in range(1,6):
        run_case(graph, store, n, "offline")
    # Rebuild graph and checkpointer, retaining the same in-memory Store object.
    # This is NOT a process restart; actual restart test is in Colab.
    graph = make_graph(store, InMemorySaver(), interpreter=scripted)
    for n in range(6,9):
        run_case(graph, store, n, "offline")
    print(capsys.readouterr().out)

def invoke(store, p, text="test", today=date(2027,3,8), family="rina"):
    g=make_graph(store, InMemorySaver(), interpreter=lambda _:p)
    return ask(g,text,uuid4().hex,family,today)

def test_seven_day_boundary():
    s=InMemoryStore()
    for d, dish in [("2027-03-01","Tomato Pasta"),("2027-03-02","Vegetable Stir-Fry")]:
        s.put(("rina","dinners"),f"{d}:{dish.lower()}",{"dish":dish,"eaten_on":d,"in_recipe_list":True})
    r=invoke(s,TurnPlan(intent="recommend",max_minutes=20))
    names={row["name"] for row in tool_result(r,"find_recipes")["recipes"]}
    assert "Tomato Pasta" in names
    assert "Vegetable Stir-Fry" not in names

def test_uncertain_clearance_keeps_allergy():
    s=InMemoryStore()
    s.put(("rina","restrictions"),"allergy:adam:nuts",{"kind":"allergy","person":"Adam","ingredient":"nuts","updated_on":"2027-03-01"})
    evidence="The doctor says Adam may no longer be allergic to nuts"
    p=TurnPlan(intent="recommend",max_minutes=15,restrictions=[RestrictionChange(action="remove",kind="allergy",person="Adam",ingredient="nuts",evidence=evidence)])
    r=invoke(s,p,evidence)
    assert s.get(("rina","restrictions"),"allergy:adam:nuts")
    assert "Pesto Gnocchi" not in {x["name"] for x in tool_result(r,"find_recipes")["recipes"]}

def test_repeat_dinner_write_idempotent():
    s=InMemoryStore()
    text="We made the tomato pasta last night"
    p=TurnPlan(intent="acknowledge",dinners=[DinnerChange(action="record",dish="tomato pasta",days_ago=1,evidence=text)])
    invoke(s,p,text); invoke(s,p,text)
    assert len(list(all_items(s,("rina","dinners"))))==1

def test_family_scope_with_shared_thread():
    s=InMemoryStore()
    g=make_graph(s,InMemorySaver(),interpreter=scripted)
    ask(g,SCENARIOS[0][3],"same","rina",SCENARIOS[0][1])
    result=ask(g,SCENARIOS[7][3],"same","dan",SCENARIOS[7][1])
    assert tool_result(result,"inspect_memory")["restrictions"]==[]
    assert len([m for m in result["messages"] if getattr(m,"type",None)=="human"])==1

def test_made_up_evidence_cannot_remove_allergy():
    s=InMemoryStore()
    s.put(("rina","restrictions"),"allergy:adam:nuts",{"kind":"allergy","person":"Adam","ingredient":"nuts","updated_on":"2027-03-01"})
    p=TurnPlan(intent="recommend",max_minutes=15,restrictions=[RestrictionChange(action="remove",kind="allergy",person="Adam",ingredient="nuts",evidence="Doctor says Adam is no longer allergic to nuts")])
    r=invoke(s,p,"Hello")
    assert "Pesto Gnocchi" not in {x["name"] for x in tool_result(r,"find_recipes")["recipes"]}
