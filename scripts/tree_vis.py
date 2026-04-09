import time
from pathlib import Path
from typing import Optional, Union

import graphviz

from mcts_mdp import action_node, tree_node

def convert_history_to_string(history):
    name = 'S'

    for h in history:
        name += str(h[0])
        if h[1] == True:
            name += 'F'
        elif h[1] == False:
            name += 'M'
        elif h[1] == 'keep':
            name += "K"
        else:
            name += "E"
    
    return name

def create_vis_tree(root_node: tree_node, output_dir: Optional[Union[str, Path]] = None, view: bool = False):
    tree = graphviz.Digraph("MCTS_tree")
    node_list = [root_node]
    tree.attr('node', shape='record')
    tree.node(convert_history_to_string(root_node.history))
    while node_list:
        node_add = node_list.pop(0)
        if node_add.type == "state":
            node_name = convert_history_to_string(node_add.history)
            
            # if (node_add.remain_budget == 0.02):
            # print(f"vis state node history {node_add.history} and remain budget {node_add.remain_budget}")
            # print(f"state node name is {node_name}")

            tree.attr('node', shape='record')
            if node_add.remain_budget > 0.1:
                tree.node(node_name, rf"{{{node_name}|rb: {node_add.remain_budget:.2f}|a: {node_add.action_set}|v: {node_add.uncertainty:.2f}}}")
            else:
                tree.node(node_name, rf"{{{node_name}|rb: {node_add.remain_budget:.2f}|a: {node_add.action_set}|ev: {node_add.uncertainty:.2f}}}")

            if node_add.parent_node is not None:
                parent_node_name = convert_history_to_string(node_add.parent_node.parent_node.history) + str(node_add.parent_node.action)
                # print(f"vis state node history {node_add.history} and remain budget {node_add.remain_budget}")
                # print(f"state node name is {node_name}")
                # print(f"link to parent action node {parent_node_name}")
                # print(f"parent of parent history is {node_add.parent_node.parent_node.history}")
                if node_add.visited_target_found:
                    tree.edge(parent_node_name, node_name, label=f"Find: {node_add.parent_node.prob_catch:.3f}")
                else:
                    tree.edge(parent_node_name, node_name, label=f"Miss: {1 - node_add.parent_node.prob_catch:.3f}")

            for a_node in node_add.action_nodes.values():
                if a_node is not None:
                    # print(f"add node to vis with history {node_add.history} and action {a_node.action}")
                    node_list.append(a_node)
        
        if node_add.type == "action":
            node_name = convert_history_to_string(node_add.parent_node.history) + str(node_add.action)
            parent_node_name = convert_history_to_string(node_add.parent_node.history)
            
            # print(f"vis action node history {node_add.parent_node.history} action {node_add.action}")
            # print(f"action node name is {node_name}")
            
            tree.attr('node', shape='ellipse')
            # print(f"parent state node is {parent_node_name}")
            tree.node(node_name, label=rf"{node_name}\nv:{node_add.value:.2f}\nt_F:{node_add.catch_time:.2f}\nt_L:{node_add.loss_time:.2f}")
            tree.edge(parent_node_name, node_name, label=f"vc: {node_add.visit_count}")

            if node_add.result[0] is not None:
                # print(f"miss: adding state node with history {node_add.result[0].history}")
                node_list.append(node_add.result[0])
            if node_add.result[1] is not None:
                # print(f"find: adding state node with history {node_add.result[1].history}")
                node_list.append(node_add.result[1])

    timestamp = int(time.time())
    if output_dir is None:
        output_dir = Path(__file__).resolve().parents[1] / "results" / "tree_vis"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = output_dir / f"MCTS_tree_{timestamp % 10000}"
    output_path = tree.render(filename=str(filename), format="pdf", cleanup=True, view=view)
    return output_path
