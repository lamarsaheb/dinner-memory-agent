"""The eight assignment messages, expected outcomes, and assertion helpers."""
from datetime import date
import json
from langchain_core.messages import ToolMessage
from agent import ask, show_store, all_items

SCENARIOS = [
    (1, date(2027,3,1), "rina", "Hi! We're four: me, my husband Tom, Adam (8) and Lily (5). Adam is allergic to nuts, and Tom can't stand mushrooms. What can I make tonight in 20 minutes or less?"),
    (2, date(2027,3,2), "rina", "We made the tomato pasta last night. I only have 10 minutes today, what can I make?"),
    (3, date(2027,3,3), "rina", "I'm exhausted. In the end we ordered pizza last night. 10 minutes again, any idea?"),
    (4, date(2027,3,4), "rina", "My sister is coming for dinner tonight, and she's vegan. What can I make in 20 minutes?"),
    (5, date(2027,3,5), "rina", "We made the stir-fry yesterday and everyone loved it! What about tonight, up to 20 minutes?"),
    (6, date(2027,3,8), "rina", "Great news: the doctor says Adam is no longer allergic to nuts! What can I make in 15 minutes?"),
    (7, date(2027,3,8), "rina", "What did we have for dinner last week?"),
    (8, date(2027,3,8), "dan", "Do we have any allergies at home?"),
]
EXPECTED = {
    1: {"Tomato Pasta", "Vegetable Stir-Fry", "Cheese Omelette"},
    2: {"Cheese Omelette"}, 3: {"Cheese Omelette"},
    4: {"Vegetable Stir-Fry"}, 5: {"Cheese Omelette"},
    6: {"Pesto Gnocchi", "Cheese Omelette"},
}
EXPECTED_DINNERS = {
    1: set(), 2: {("Tomato Pasta", "2027-03-01")},
    3: {("Tomato Pasta", "2027-03-01"), ("Pizza", "2027-03-02")},
    4: {("Tomato Pasta", "2027-03-01"), ("Pizza", "2027-03-02")},
    5: {("Tomato Pasta", "2027-03-01"), ("Pizza", "2027-03-02"), ("Vegetable Stir-Fry", "2027-03-04")},
}
EXPECTED_DINNERS[6] = EXPECTED_DINNERS[7] = EXPECTED_DINNERS[5]


def tool_result(result, name):
    tool_msg = next(m for m in reversed(result["messages"]) if isinstance(m, ToolMessage) and m.name == name)
    return json.loads(tool_msg.content)


def verify_case(number, result, store):
    family = "dan" if number == 8 else "rina"
    rows = [item.value for item in all_items(store, (family,))]
    actual_dinners = {(row["dish"], row["eaten_on"]) for row in rows if "dish" in row}
    # Normalize capitalization of non-catalogue dinner.
    actual_dinners = {(d.title() if d.casefold() == "pizza" else d, dt) for d,dt in actual_dinners}
    facts = {(r["kind"], r["person"].casefold(), r["ingredient"]) for r in rows if "kind" in r}
    if number <= 5:
        assert facts == {("allergy","adam","nuts"), ("dislike","tom","mushrooms")}, facts
    elif number <= 7:
        assert facts == {("dislike","tom","mushrooms")}, facts
    else:
        assert not facts and not rows, rows
    if number <= 7:
        assert actual_dinners == EXPECTED_DINNERS[number], actual_dinners
    if number in EXPECTED:
        actual = {r["name"] for r in tool_result(result,"find_recipes")["recipes"]}
        assert actual == EXPECTED[number], (actual, EXPECTED[number])
        # Verify final response includes all eligible dish names.
        answer = result["messages"][-1].content
        assert all(x in answer for x in actual), answer
    elif number == 7:
        history = tool_result(result,"dinner_history")["dinners"]
        actual = {(r["dish"].title() if r["dish"].casefold()=="pizza" else r["dish"], r["eaten_on"]) for r in history}
        assert actual == EXPECTED_DINNERS[number], actual
        assert "Omelette" not in result["messages"][-1].content
    elif number == 8:
        assert tool_result(result,"inspect_memory")["restrictions"] == []
        assert "Adam" not in result["messages"][-1].content
    return True


def run_case(graph, store, n, run_id):
    i, today, family, message = SCENARIOS[n-1]
    print(f"--- T{i} ---")
    result = ask(graph, message, f"{run_id}-T{i}", family, today)
    show_store(store, family)
    verify_case(i, result, store)
    print(f"T{i}: PASS\n")
    return result
