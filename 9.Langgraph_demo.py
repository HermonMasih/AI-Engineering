from langgraph.graph import StateGraph, MessagesState, START, END
from typing import TypedDict

class State(TypedDict):
    number:int

def double(state:State) -> dict:
    number = state['number']
    newnum = 2*number
    print('In Double')
    print('New Number:', newnum)
    return {'number':newnum}

def decision(state:State) -> str:
    print('In Decision')
    if state['number']<100:
        return 'double'
    else:
        return 'finish'

def finish(state:State) -> dict:
    number = state['number']
    print('In Finish')
    print('Number:', number)
    return {'number':number}

graph = StateGraph(State)

# register nodes
graph.add_node('double',double)
graph.add_node('finish',finish)

# set entry point for langgraph
graph.set_entry_point('double')

graph.add_conditional_edges(
    'double',
    decision,
    {'double':'double', 'finish': 'finish'}
)
graph.add_edge('finish', END)

if __name__ == '__main__':
    graph = graph.compile()
    graph.invoke({'number':5})