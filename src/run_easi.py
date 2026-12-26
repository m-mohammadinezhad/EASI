"""EASI v4: calibrate on reference models, or score any number of models with saved weights.
Requires Python 3.10+, networkx, python-louvain, numpy, pandas, scikit-learn and XlsxWriter.
"""
from pathlib import Path
import argparse
import re
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Dict, List, Any, Tuple
import networkx as nx
import community as community_louvain
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Primary Summary fields: LSS, EASI and Rank. Top10 is for comparison only.
# Quick start (VS Code)
# 1. Set CALIBRATION_DIR to the reference models and choose ALPHA and BETA.
# 2. Run with MODE = "calibration" to save results_calibration/weights.json.
# 3. Switch MODE to "expert" or "injection" and press Run again.
# 4. Both reuse weights.json and write to separate results folders.
# 5. Legacy "fixed" mode remains available for custom input folders.


ROOT = Path(__file__).resolve().parent
MODE = "calibration"  # "calibration", "expert", "injection" or "fixed"
CALIBRATION_DIR = ROOT.parent / "data" / "reference"
EXPERT_DIR = ROOT / "models_expert_12"
INJECTION_DIR = ROOT / "models_injection"
PICK_INJECTION_FOLDER = True  # Prompt only in injection mode without --input.
FIXED_DIR = EXPERT_DIR
# Injection: add Name.xml and Name-Noisy.xml or Name-Noisy-2.xml, etc.
ALPHA = 0.5
BETA = 0.5  # PCA share, used during calibration only
WEIGHTS_FILE = ROOT / "results_calibration" / "weights.json"
# Fixed mode uses both parameters saved with the weights.
LOCAL = ['GodObject','CyclicDependency','MessageChain','DeadElement','ChattyService']
GLOBAL = ['S1','S2','S3','S4']


def compute_s2_dense_structure(
    G: nx.DiGraph,
    threshold: float = 1.75
):
    """
    S2: Dense Structure
    Binary detection on the mean out-degree of non-isolated nodes.
    """

    if not G.is_directed():
        raise ValueError("S2 requires a directed graph.")

    num_nodes = sum(d > 0 for _, d in G.degree())
    num_edges = G.number_of_edges()

    avg_out_degree = (
        num_edges / num_nodes
        if num_nodes > 0 else 0.0
    )

    S2 = float(avg_out_degree > threshold)

    return {
        "S2": S2,
        "avg_out_degree": avg_out_degree,
        "dense_threshold": threshold
    }





def compute_s4_hub_modularization(H: nx.DiGraph):
    """RWTH-style external relation counts followed by directed anchor reachability."""
    if not H.is_directed() or H.is_multigraph():
        raise ValueError("S4 expects a directed simple projection with relationship types.")
    structural = ("Aggregation", "Realization", "Composition", "Assignment")
    peers, incoming, outgoing = defaultdict(set), defaultdict(list), defaultdict(list)
    for u, v, data in H.edges(data=True):
        labels = data.get("s4_types", (data.get("type") or data.get("Label"),))
        for label in labels:
            kind = (label or "").replace("Realisation", "Realization")
            if any(name in kind for name in structural):
                if H.nodes[u].get("ArchimateLayer") == H.nodes[v].get("ArchimateLayer"):
                    peers[u].add(v)
                    peers[v].add(u)
            elif kind:
                outgoing[u].append(v)
                incoming[v].append(u)
    hubs, clusters = set(), set()
    for u, neighbors in peers.items():
        cluster = neighbors | {u}
        fanin = sum(v not in cluster for a in cluster for v in incoming[a])
        fanout = sum(v not in cluster for a in cluster for v in outgoing[a])
        if fanin > 7 and fanout > 7:
            hubs.add(u)
            clusters.add(frozenset(cluster))
    # Traverse all original arcs backwards. Count each vertex only once.
    reached = set(hubs)
    stack = list(hubs)
    while stack:
        for v in H.pred[stack.pop()]:
            if v not in reached:
                reached.add(v)
                stack.append(v)
    active = sum(degree > 0 for _, degree in H.degree())
    return dict(S4=len(reached) / active if active else 0.0,
                num_hub_nodes=len(hubs), num_hub_clusters=len(clusters),
                num_active_nodes=active, num_reaching_hub=len(reached),
                hub_fanin_min=8, hub_fanout_min=8)


def compute_s1_modularity(H: nx.Graph):
    """
    S1: Weak / Low Modularity
    S1 = 1 - Q
    where Q is Louvain modularity.
    """

    # Build an unweighted projection in a stable order using XML identifiers.
    # Exclude isolates only here. They still participate in other indicators.
    active = nx.Graph()
    active.add_nodes_from(sorted(u for u, degree in H.degree if degree > 0))
    active.add_edges_from(sorted(tuple(sorted((u, v))) for u, v in H.edges()))
    H = active
    S1 = 0.0
    Q = 0.0
    num_communities = 0

    if H.number_of_nodes() > 1 and H.number_of_edges() > 0:
        partition = community_louvain.best_partition(H, random_state=42)
        Q = community_louvain.modularity(partition, H)
        S1 = 1.0 - Q
        num_communities = len(set(partition.values()))

    return {
        "S1": S1,
        "Q_modularity": Q,
        "num_communities": num_communities
    }


def compute_s3_strict_layers(G: nx.DiGraph, layer_attr="layer"):
    """
    S3: Strict Layers Violation
    Ratio of edges that violate allowed layer dependencies.
    """

    allowed_layer_pairs = {
        ("Strategy", "Strategy"),
        ("Business", "Business"),
        ("Application", "Application"),
        ("Technology", "Technology"),
        ("Motivation", "Business"),
        ("Business", "Motivation"),
        ("Strategy", "Business"),
        ("Business", "Application"),
        ("Application", "Technology"),
        ("Technology", "Application"),
        ("Application", "Business")
    }

    violating_edges = 0
    inter_layer_edges = 0

    for u, v in G.edges():

        lu = G.nodes[u].get(layer_attr)
        lv = G.nodes[v].get(layer_attr)

        if lu is None or lv is None:
            continue
        if lu == "Other" or lv == "Other":
            continue
        if lu != lv:
            inter_layer_edges += 1
            if (lu, lv) not in allowed_layer_pairs:
                violating_edges += 1

    S3 = violating_edges / inter_layer_edges if inter_layer_edges > 0 else 0.0

    return {
        "S3": S3,
        "num_strict_viol_edges": violating_edges,
        "num_inter_layer_edges": inter_layer_edges
    }


def is_service_type(elem_type: str) -> bool:
    t = (elem_type or "").lower()
    return any(s in t for s in ["businessservice", "applicationservice", "technologyservice"])


def detect_chatty_services(G, element_details, threshold=3):
    service_nodes = [n for n in G.nodes() if is_service_type(element_details.get(n, {}).get("type", ""))]
    chatty_nodes = []

    for node in service_nodes:
        interactions = 0
        neighbors = set(G.successors(node)).union(set(G.predecessors(node)))
        for nbr in neighbors:
            nbr_type = element_details.get(nbr, {}).get("type", "").lower()
            if "service" in nbr_type:
                interactions += 1
        if interactions > threshold:
            chatty_nodes.append(node)

    return chatty_nodes


def detect_cyclic_dependencies(G, element_details):
    cycles_info = defaultdict(list)
    for scc in nx.strongly_connected_components(G):
        if len(scc) <= 1:
            continue
        cycle = list(scc)
        cycle_with_names = [
            f"{element_details.get(node_id, {}).get('name', node_id)} ({node_id})"
            for node_id in cycle
        ]
        for node_id in cycle:
            cycles_info[node_id].append(cycle_with_names)
    return dict(cycles_info)


def detect_dead_element(G, element_details, smells):
    orphaned = []
    for node in G.nodes():
        if G.in_degree(node) == 0 and G.out_degree(node) == 0:
            smells[node].append("DeadElement")
            orphaned.append((node, element_details.get(node, {}).get("name", node)))
    return orphaned


def detect_god_object(G, element_details, smells, function_threshold=3, service_threshold=2):
    god_candidates = []
    for node in G.nodes():
        node_type = element_details.get(node, {}).get("type", "").lower()
        if "applicationcomponent" not in node_type:
            continue

        services = set()
        functions = set()

        for nbr in set(G.successors(node)).union(set(G.predecessors(node))):
            nbr_type = element_details.get(nbr, {}).get("type", "").lower()
            if "applicationservice" in nbr_type or "applicationinterface" in nbr_type:
                services.add(nbr)
            if "applicationfunction" in nbr_type:
                functions.add(nbr)

        service_count = len(services)
        function_count = len(functions)

        if service_count <= service_threshold and function_count > function_threshold:
            smells[node].append("GodObject")
            name = element_details.get(node, {}).get("name", node)
            god_candidates.append((node, name, service_count, function_count))

    return god_candidates


def detect_message_chain(G, element_details, allowed_rel_types, min_len=2, max_len=15):
    mcnodes = set()

    def is_service_node(n):
        return is_service_type(element_details.get(n, {}).get("type", ""))

    service_nodes = [n for n in G.nodes() if is_service_node(n)]
    if not service_nodes:
        return mcnodes

    for start in service_nodes:
        stack = [(start, [start])]
        while stack:
            current, path = stack.pop()
            if min_len <= len(path) <= max_len:
                mcnodes.update(path)
            if len(path) >= max_len:
                continue
            for succ in G.successors(current):
                rel_type = G[current][succ].get("type", "")
               # if rel_type not in allowed_rel_types:
                #    continue
                if not is_service_node(succ):
                    continue
                if succ in path:
                    continue
                stack.append((succ, path + [succ]))

    return mcnodes


SEED = 42


ALLOWED_REL_TYPES_FOR_MC = {
    "TriggeringRelation",
    "FlowRelationship",
    "AssociationRelationship",
    "AssignmentRelationship",
    "ServingRelationship",
}


def infer_layer_from_xsi_type(xsi_type: str | None) -> str:
    t = xsi_type.lower() if xsi_type else ""

    if "capability" in t or "resource" in t or "courseofaction" in t or "strategy" in t:
        return "Strategy"
    if "business" in t:
        return "Business"
    if "application" in t:
        return "Application"
    if (
        "technology" in t
        or "node" in t
        or "device" in t
        or "systemsoftware" in t
        or "artifact" in t
        or "path" in t
        or "network" in t
    ):
        return "Technology"
    if "motivation" in t or "requirement" in t or "constraint" in t or "driver" in t or "goal" in t:
        return "Motivation"
    return "Other"


def parse_archimate_model(xml_file_path: str):
    tree = ET.parse(xml_file_path)
    root = tree.getroot()

    ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""

    G = nx.DiGraph()
    layer_info = {}
    element_details = {}
    elements_rows = []
    relationships_rows = []

    elements_parent = root.find(f"{ns}elements")
    if elements_parent is not None:
        for elem in elements_parent.findall(f"{ns}element"):
            elem_id = elem.attrib.get("identifier") or elem.attrib.get("id")
            if not elem_id:
                continue

            xsi_type = elem.attrib.get("{http://www.w3.org/2001/XMLSchema-instance}type")
            name_el = elem.find(f"{ns}name")
            name = name_el.text.strip() if name_el is not None and name_el.text else None
            layer = infer_layer_from_xsi_type(xsi_type)

            G.add_node(elem_id, name=name, xsi_type=xsi_type, layer=layer, ArchimateLayer=layer)
            layer_info[elem_id] = layer
            element_details[elem_id] = {
                "name": name,
                "type": xsi_type,
                "layer": layer,
            }

            elements_rows.append({
                "id": elem_id,
                "name": name,
                "type": xsi_type,
                "layer": layer,
            })

    rels_parent = root.find(f"{ns}relationships")
    if rels_parent is not None:
        for rel in rels_parent.findall(f"{ns}relationship"):
            src = rel.attrib.get("source")
            tgt = rel.attrib.get("target")
            rel_type = rel.attrib.get("{http://www.w3.org/2001/XMLSchema-instance}type")
            rel_id = rel.attrib.get("identifier") or rel.attrib.get("id")

            if src in G and tgt in G:
                G.add_edge(src, tgt, rel_type=rel_type, type=rel_type, Label=rel_type, id=rel_id)
                G[src][tgt].setdefault("s4_types", []).append(rel_type)
                relationships_rows.append({
                    "id": rel_id,
                    "source": src,
                    "target": tgt,
                    "type": rel_type,
                })

    return G, layer_info, element_details, elements_rows, relationships_rows


def detect_local_smells(G: nx.DiGraph, layer_info: Dict[str, str], element_details: Dict[str, Dict[str, Any]]):
    smells = defaultdict(list)

    detect_god_object(G, element_details, smells, function_threshold=3, service_threshold=2)
    detect_dead_element(G, element_details, smells)

    mc_nodes = detect_message_chain(
        G,
        element_details,
        allowed_rel_types=ALLOWED_REL_TYPES_FOR_MC,
        min_len=4,
        max_len=10,
    )
    for node_id in mc_nodes:
        smells[node_id].append("MessageChain")

    cycles = detect_cyclic_dependencies(G, element_details)
    for node_id in cycles.keys():
        smells[node_id].append("CyclicDependency")

    chatty_nodes = detect_chatty_services(G, element_details)
    for node_id in chatty_nodes:
        smells[node_id].append("ChattyService")

    return dict(smells), cycles


def compute_S_components_for_graph(G: nx.DiGraph) -> Dict[str, Any]:
    if not G.is_directed():
        raise ValueError("S3 and S4 require directed input")
    H = G.to_undirected()

    num_nodes = H.number_of_nodes()
    num_edges = H.number_of_edges()

    s1_result = compute_s1_modularity(H)
    s2_result = compute_s2_dense_structure(G)
    s3_result = compute_s3_strict_layers(G, layer_attr="layer")
    s4_result = compute_s4_hub_modularization(G)

    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "Q_modularity": s1_result.get("Q_modularity", 0.0),
        "num_communities": s1_result.get("num_communities", 0),
        "S1": s1_result.get("S1", 0.0),
        "S2": s2_result.get("S2", 0.0),
        "avg_out_degree": s2_result["avg_out_degree"],
        "dense_threshold": s2_result.get("dense_threshold", 0.0),
        "S3": s3_result.get("S3", 0.0),
        "num_strict_viol_edges": s3_result.get("num_strict_viol_edges", 0),
        "num_inter_layer_edges": s3_result.get("num_inter_layer_edges", 0),
        "S4": s4_result.get("S4", 0.0),
        "num_hub_nodes": s4_result.get("num_hub_nodes", 0),
        "num_active_nodes": s4_result["num_active_nodes"],
        "num_hub_clusters": s4_result["num_hub_clusters"],
        "num_reaching_hub": s4_result["num_reaching_hub"],
        "hub_fanin_min": s4_result["hub_fanin_min"],
        "hub_fanout_min": s4_result["hub_fanout_min"],
    }


def betweenness(G):
    bc=nx.betweenness_centrality(G,normalized=False)
    peak=max(bc.values(),default=0) or 1
    return {i:v/peak for i,v in bc.items()}

def injection_pairs(folder):
    """Match each injection to its baseline and reject unused inputs."""
    files = {}
    native = []
    for path in sorted(folder.rglob('*')):
        if not path.is_file():
            continue
        name = path.relative_to(folder).as_posix()
        if path.suffix.lower() == '.archimate':
            native.append(name)
        elif path.suffix.lower() == '.xml':
            if name.casefold() in files:
                raise ValueError(f'Duplicate XML name: {name}')
            files[name.casefold()] = name
    for name in native:
        xml = name[:-len('.archimate')] + '.xml'
        if xml.casefold() not in files:
            raise ValueError(f'Export {name} as ArchiMate Exchange XML: {xml}')
        print(f'Ignoring native file {name}. Using {xml}.')
    ordered, used, labels = [], set(), set()
    for name in files.values():
        match = re.fullmatch(r'(.+)-Noisy(?:-([1-9][0-9]*))?[.]xml', name, re.I)
        if not match:
            continue
        stem, number = match.groups()
        base = stem + '.xml'
        before = files.get(base.casefold())
        if before is None:
            raise ValueError(f'Missing baseline {base} for {name}')
        label = before[:-4]
        if number:
            label += '-' + number
        if label.casefold() in labels:
            raise ValueError(f'Ambiguous comparison label: {label}')
        labels.add(label.casefold())
        used.update((before, name))
        ordered.append((before, int(number or 0), label, name))
    unused = sorted(set(files.values()) - used)
    if unused or not ordered:
        raise ValueError(f'Expected Name.xml and Name-Noisy[-N].xml. Unpaired: {unused}')
    return [(label, base, after) for base, _, label, after in sorted(ordered)]


def extract(folder, xml_only=False):
    models, nodes, edges = [], [], []
    for path in sorted(folder.rglob('*'), key=lambda p: p.relative_to(folder).as_posix()):
        if not path.is_file() or path.suffix.lower() not in ('.xml','.archimate'):
            continue
        if xml_only and path.suffix.lower() != '.xml':
            continue
        mid = path.relative_to(folder).as_posix()
        G, layers, details, elements, rels = parse_archimate_model(path)
        if not G:
            raise ValueError(f'{mid}: no elements. Expected ArchiMate Exchange XML.')
        smells, cycles = detect_local_smells(G, layers, details)
        central = betweenness(G)
        for node in G:
            found = smells.get(node, [])
            nodes.append(dict(model_id=mid, node_id=node, **details[node],
                              in_degree=G.in_degree(node), out_degree=G.out_degree(node),
                              centrality=central[node], **{k:int(k in found) for k in LOCAL},
                              smells=', '.join(found),
                              SCC_members=' | '.join(sorted(cycles[node][0])) if node in cycles else ''))
        edges.extend(dict(model_id=mid, **r) for r in rels)
        row = compute_S_components_for_graph(G)
        row["duplicate_ids"] = len(elements)-len(G)
        row['undirected_edges'] = row.pop('num_edges')
        models.append(dict(model_id=mid, **row, directed_edges=G.number_of_edges(),
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        if len(models)%50 == 0:
            print(len(models), 'models extracted', flush=True)
    if not models:
        raise ValueError(f'No XML files under {folder}')
    n = pd.DataFrame(nodes)
    f = pd.DataFrame(models).set_index('model_id').join(n.groupby('model_id')[LOCAL].mean())
    return f, n, pd.DataFrame(edges, columns=['model_id','id','source','target','type'])


def calibrate(f):
    result = dict(models=len(f), seed=42, alpha=ALPHA, beta=BETA,
                  source='Hybrid PCA + equal', schema='easi-rank-active-uncapped-stableS1-activeS2-rwthReach-v3')
    for group, cols in [('local',LOCAL),('global',GLOBAL)]:
        x = StandardScaler().fit_transform(f[cols])
        if len(f)<2 or not x.any():
            raise ValueError(f'Insufficient variation for {group} PCA. Use reference weights.')
        pc = PCA(n_components=1, svd_solver='full').fit(x)
        v = pc.components_[0]
        w = abs(v)/abs(v).sum()
        # Round to 10,000 units, assigning residual units by largest remainder.
        units = np.floor(w*10000).astype(int)
        order = np.argsort(units-w*10000, kind='stable')
        units[order[:10000-units.sum()]] += 1
        pca = units / 10000
        result[group+'_pca'] = dict(zip(cols, pca.tolist()))
        hybrid = BETA*pca + (1-BETA)/len(cols)
        result[group] = dict(zip(cols, hybrid.tolist()))
        result[group+'_raw'] = dict(zip(cols,w.tolist()))
        result[group+'_pc1'] = dict(zip(cols,v.tolist()))
        result[group+'_variance'] = float(pc.explained_variance_ratio_[0])
    return result


def score(f, n, weights):
    for group, cols in [('local',LOCAL),('global',GLOBAL)]:
        w = weights[group]
        if set(w)!=set(cols) or min(w.values())<0 or abs(sum(w.values())-1)>1e-10:
            raise ValueError(f'Invalid {group} weights')
    alpha = weights['alpha']
    b = sum(n[k]*weights['local'][k] for k in LOCAL)
    n['B'] = b
    n['LSS_node'] = b+n.centrality*b*(1-b)
    g = sum(f[k]*weights['global'][k] for k in GLOBAL)
    # Exact directed centrality and rank-based aggregation are used for v4.
    n['node_rank'] = n.groupby('model_id')['LSS_node'].rank(ascending=False,method='first').astype(int)
    rank = n['node_rank'].astype(float)
    n['rank_contribution'] = n['LSS_node'] / (rank * (rank + 1))
    rows = []
    for mid, sub in n.groupby('model_id', sort=False):
        values = sub.LSS_node
        k = (len(sub)+9)//10
        smelly = values[sub[LOCAL].any(axis=1)]
        rows.append([mid,g[mid], values.mean(),values.nlargest(k).mean(),
                     smelly.mean() if len(smelly) else 0, len(sub),k,len(smelly)])
    out = pd.DataFrame(rows,columns=['model_id','GSS','LSS_mean','LSS_top10','LSS_smelly',
                                     'nodes','k','SmellCount'])
    for suffix in ['mean','top10','smelly']:
        out['EASI_'+suffix] = alpha*out['LSS_'+suffix]+(1-alpha)*out.GSS
    out['LSS'] = out.model_id.map(n.groupby('model_id').rank_contribution.sum())
    out['EASI'] = alpha*out.LSS+(1-alpha)*out.GSS
    out = out.sort_values(['EASI','model_id'],ascending=[False,True]).reset_index(drop=True)
    out['Rank'] = out.EASI.rank(method='min',ascending=False).astype(int)
    return out


def export(folder, f, n, edges, w, mode, pairs=()):
    n = n.copy()
    s = score(f,n,w)
    s = s.join(n.groupby('model_id')[LOCAL].sum(),on='model_id').join(f[GLOBAL],on='model_id')
    weights = pd.DataFrame([
        [group,key,w[group][key],w[group+'_raw'][key],w[group+'_pc1'][key],
         w[group+'_variance'],w['models'],w['source'],mode,w['alpha'],w['beta'],w[group+'_pca'][key],1/len(cols)]
        for group,cols in [('local',LOCAL),('global',GLOBAL)] for key in cols],
        columns=['group','indicator','applied','PCA_raw','PC1','variance_ratio','fit_models',
                 'fit_source','run_mode','alpha','beta','PCA_rounded','Equal'])
    folder.mkdir(exist_ok=True,parents=True)
    stats = f.reset_index()
    stats = stats[['model_id']+GLOBAL+[c for c in stats if c not in GLOBAL+['model_id']]]
    tables = {'Summary':s, 'Weights':weights, 'Features':stats, 'Nodes':n,
              'Relationships':edges}
    if mode == 'injection':
        scores = s.set_index('model_id').join(f[['directed_edges','num_active_nodes','avg_out_degree']])
        metrics = ['LSS','GSS','EASI'] + LOCAL + GLOBAL + ['nodes','directed_edges','num_active_nodes','avg_out_degree','SmellCount']
        changes = []
        effects = []
        by_file = {base: 'Baseline' for _, base, _ in pairs}
        by_label = {}
        names = dict(GodObject='God Object', CyclicDependency='Cyclic Dependency',
                     MessageChain='Message Chain', DeadElement='Dead Element',
                     ChattyService='Chatty Service')
        for label, before, after in pairs:
            delta = scores.loc[after,metrics] - scores.loc[before,metrics]
            # Positive net changes in flagged nodes for each smell type.
            added = ', '.join(f'{names[k]} (+{int(delta[k])})' for k in LOCAL if delta[k] > 0)
            by_file[after] = by_label[label] = added or 'No increase'
            for k in metrics:
                changes.append([label,k,scores.at[before,k],scores.at[after,k],delta[k]])
            parts = [w['alpha']*delta.LSS]+[(1-w['alpha'])*w['global'][k]*delta[k] for k in GLOBAL]
            if not np.isclose(sum(parts),delta.EASI,atol=1e-12,rtol=0):
                raise ValueError(f'Inconsistent change for {label}')
            effects.append([label,*parts,delta.EASI])
        tables['Injection'] = pd.DataFrame(changes,columns=['Model','Metric','Before','After','Delta'])
        tables['EASI_Change'] = pd.DataFrame(effects,columns=['Model','From_LSS','From_S1','From_S2','From_S3','From_S4','Delta_EASI'])
        s.insert(1, 'Added Smells', s.model_id.map(by_file))
        for tab in ['Injection', 'EASI_Change']:
            data = tables[tab]
            data.insert(1, 'Added Smells', data.Model.map(by_label))
    opts = {'strings_to_formulas' :False,'strings_to_urls':False}
    with pd.ExcelWriter(folder/("EASI_"+mode+".xlsx"),engine='xlsxwriter',
                        engine_kwargs={'options':opts}) as writer:
        book = writer.book
        header = book.add_format(dict(bold=True,bg_color='#133955',font_color='white',valign='vcenter'))
        num = book.add_format({'num_format':'0.00000'})
        for title,df in tables.items():
            df.to_excel(writer,sheet_name=title,index=False)
            sh = writer.sheets[title]
            sh.freeze_panes(1,1)
            sh.autofilter(0,0,len(df),len(df.columns)-1)
            sh.set_row(0,24)
            for i,c in enumerate(df):
                sh.write(0,i,c,header)
                width = 43 if c in ['model_id','name','node_id','id','source','target','smells','SCC_members'] else max(15,len(c)+3)
                if c == 'Added Smells':
                    width = max(30, df[c].str.len().max() + 6)
                if c == 'Model':
                    width = 21
                if c == 'Metric':
                    width = 24
                sh.set_column(i,i,width,num if df[c].dtype.kind=='f' else None)
        sh = writer.sheets['Summary']
        from xlsxwriter.utility import xl_col_to_name
        def col(key):
            return xl_col_to_name(s.columns.get_loc(key))
        for r,row in enumerate(s.itertuples(index=False), 2):
            formula = '+'.join(f'VLOOKUP(A{r},Features!$A$2:$E${len(f)+1},{j+2},FALSE)*Weights!$C${j+7}' for j in range(4))
            sh.write_formula(r-1,s.columns.get_loc('GSS'),'='+formula,num,row.GSS)
            for suffix in ('_mean','_top10','_smelly',''):
                key = 'EASI' + suffix
                expr = f"=Weights!$J$2*{col('LSS'+suffix)}{r}+(1-Weights!$J$2)*{col('GSS')}{r}"
                sh.write_formula(r-1,s.columns.get_loc(key),expr,num,getattr(row,key))
        sh.write_comment(col('LSS')+'1','Rank-based LSS. Node ranks and aggregates are computed by Python. Rerun after changing weights.')
        sh.write_comment(col('EASI')+'1','Primary EASI v4 score. EASI_top10 is a comparison only.')
        idx = s.columns.get_loc('EASI')
        sh.conditional_format(1,idx,len(s),idx,{'type':'data_bar','bar_color':'#83C4BC'})
        sh = writer.sheets['Nodes']
        for r,(b,v) in enumerate(zip(n.B,n.LSS_node),2):
            expr = '+'.join(f'{c}{r}*Weights!$C${j}' for j,c in enumerate('IJKLM',2))
            sh.write_formula(r-1,15,'='+expr,num,b)
            sh.write_formula(r-1,16,f'=P{r}+H{r}*P{r}*(1-P{r})',num,v)
            sh.write_formula(r-1,18,f'=Q{r}/(R{r}*(R{r}+1))',num,n.rank_contribution.iat[r-2])
    if mode == 'injection':
        for name in ['Injection','EASI_Change']:
            tables[name].to_csv(folder/(name.lower()+'.csv'),index=False,encoding='utf-8-sig')
    s.to_csv(folder/'summary.csv',index=False,encoding='utf-8-sig')
    stats.to_csv(folder/'features.csv',index=False,encoding='utf-8-sig')
    (WEIGHTS_FILE if mode=='calibration' else folder/'weights_used.json').write_text(json.dumps(w,indent=2),encoding='utf-8')
    print(mode, len(s), 'mean EASI', s.EASI.mean(), folder,flush=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['calibration','expert','injection','fixed'], default=MODE)
    parser.add_argument('--input', type=Path)
    args = parser.parse_args()
    mode = args.mode
    dirs = dict(calibration=CALIBRATION_DIR,expert=EXPERT_DIR,injection=INJECTION_DIR,fixed=FIXED_DIR)
    if mode not in dirs:
        raise ValueError(f'Unknown mode: {mode}')
    fit = mode == 'calibration'
    source = args.input or dirs[mode]
    if mode == "injection" and PICK_INJECTION_FOLDER and args.input is None:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        try:
            chosen = filedialog.askdirectory(
                parent=root, title="Select injection models folder",
                initialdir=str(INJECTION_DIR if INJECTION_DIR.is_dir() else ROOT),
                mustexist=True)
        finally:
            root.destroy()
        if not chosen:
            print("Folder selection cancelled. No results written.")
            return
        source = Path(chosen)
    folder = WEIGHTS_FILE.parent if fit else ROOT / ('results_' + mode)
    if not source.is_dir():
        raise FileNotFoundError(f'Check input folder: {source}')
    if not fit:
        weights_path = WEIGHTS_FILE if WEIGHTS_FILE.is_file() else ROOT.parent / "experiments" / "00_calibration" / "weights.json"
        if not weights_path.is_file():
            raise FileNotFoundError(f'Run calibration first. Missing {WEIGHTS_FILE}')
        w = json.loads(weights_path.read_text(encoding='utf-8-sig'))
        if w.get('schema') != 'easi-rank-active-uncapped-stableS1-activeS2-rwthReach-v3':
            raise ValueError('Expected hybrid weights from this script. Run calibration first.')
        for group, cols in [('local', LOCAL), ('global', GLOBAL)]:
            for k in cols:
                expected = w['beta']*w[group+'_pca'][k] + (1-w['beta'])/len(cols)
                if not np.isclose(w[group][k], expected, atol=1e-12, rtol=0):
                    raise ValueError(f'Inconsistent fixed weight for {k}')
    pairs = injection_pairs(source) if mode == 'injection' else ()
    f,n,edges = extract(source, xml_only=(mode == 'injection'))
    if pairs:
        for label, base, variant in pairs:
            print(f'{label}: {base} -> {variant}')
    if mode == 'expert' and len(f) != 12:
        raise ValueError(f'Expected 12 expert models, found {len(f)}')
    if fit:
        if len(f) != 290:
            raise ValueError(f'Expected 290 reference models, found {len(f)}. No weights saved.')
        w = calibrate(f)
    if not all(0 <= w[k] <= 1 for k in ('alpha','beta')):
        raise ValueError('alpha and beta must be in [0,1]')
    print(f"Reference models: {w['models']}, alpha={w['alpha']}, beta={w['beta']}")
    export(folder,f,n,edges,w,mode,pairs)

if __name__ == '__main__':
    main()
