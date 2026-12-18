"""Writes the two CGMES models beside it: kundur13/ and two_area/, each as EQ, SSH, TP and DY.

kundur13 is Kundur's Example 13.2 as Dynawo has it (DynaSwing/Kundur_Example13, SetPoint): a
round rotor machine without controls, a transformer and two lines to an infinite bus, which is
an ExternalNetworkInjection here. two_area is the two-area system as VeraGrid's
benchmarks/dynamics_andes/kundur_ieee_no_shunt.json has it, an ANDES case: 11 buses and four
classical machines. Their data is MPL-2.0; see README.md.

    python3 generate.py
"""

import uuid
from pathlib import Path

HERE = Path(__file__).parent
CIM = "http://iec.ch/TC57/CIM100#"
PROFILES = {
    "EQ": ["http://iec.ch/TC57/ns/CIM/CoreEquipment-EU/3.0"],
    "SSH": ["http://iec.ch/TC57/ns/CIM/SteadyStateHypothesis-EU/3.0"],
    "TP": ["http://iec.ch/TC57/ns/CIM/Topology-EU/3.0"],
    "DY": ["http://iec.ch/TC57/ns/CIM/Dynamics-EU/1.0"],
}


class Ref(str):
    """An object referred to by its key, or an enumeration's value by its name."""


class Model:
    def __init__(self, name, frequency, s_base):
        self.name, self.s_base = name, s_base
        self.out = {p: [] for p in PROFILES}
        self.n_terminals = {}
        self.kv = {}
        self.voltage_levels = {}
        self.add("EQ", "BaseFrequency", "frequency", frequency=frequency)
        self.add("EQ", "GeographicalRegion", "region", name="Region")
        self.add("EQ", "SubGeographicalRegion", "subregion", name="Subregion", Region=Ref("region"))

    def id(self, key):
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"gridoxide/{self.name}/{key}"))

    def add(self, profile, cls, key, about=False, **fields):
        """One object. A field is qualified with the class declaring it, or else with `cls`."""
        attribute = f'rdf:about="#_{self.id(key)}"' if about else f'rdf:ID="_{self.id(key)}"'
        lines = [f"  <cim:{cls} {attribute}>"]
        if not about:
            lines.append(f"    <cim:IdentifiedObject.mRID>{self.id(key)}</cim:IdentifiedObject.mRID>")
        for field, value in fields.items():
            field = "IdentifiedObject.name" if field == "name" else field.replace("__", ".")
            tag = field if "." in field else f"{cls}.{field}"
            if isinstance(value, Ref):
                target = CIM + value if "." in value else f"#_{self.id(value)}"
                lines.append(f'    <cim:{tag} rdf:resource="{target}"/>')
            else:
                value = str(value).lower() if isinstance(value, bool) else value
                value = f"{value:.12g}" if isinstance(value, float) else value
                lines.append(f"    <cim:{tag}>{value}</cim:{tag}>")
        lines.append(f"  </cim:{cls}>")
        self.out[profile].append("\n".join(lines))

    def node(self, name, kv, substation):
        if kv not in self.kv.values():
            self.add("EQ", "BaseVoltage", f"base {kv}", name=f"{kv:g} kV", nominalVoltage=float(kv))
        if substation not in self.voltage_levels.values():
            self.add("EQ", "Substation", substation, name=substation, Region=Ref("subregion"))
        self.kv[name], self.voltage_levels[name] = kv, substation
        self.add("EQ", "VoltageLevel", f"level {name}", name=name,
                 Substation=Ref(substation), BaseVoltage=Ref(f"base {kv}"))
        self.add("EQ", "ConnectivityNode", f"connectivity {name}", name=name,
                 ConnectivityNodeContainer=Ref(f"level {name}"))
        self.add("TP", "ConnectivityNode", f"connectivity {name}", about=True,
                 TopologicalNode=Ref(f"node {name}"))
        self.add("TP", "TopologicalNode", f"node {name}", name=name,
                 BaseVoltage=Ref(f"base {kv}"), ConnectivityNodeContainer=Ref(f"level {name}"))

    def terminals(self, key, *nodes):
        for i, node in enumerate(nodes, 1):
            t = f"terminal {key} {i}"
            self.add("EQ", "Terminal", t, name=f"{key} {i}",
                     ACDCTerminal__sequenceNumber=i, ConductingEquipment=Ref(key),
                     ConnectivityNode=Ref(f"connectivity {node}"))
            self.add("SSH", "Terminal", t, about=True, ACDCTerminal__connected=True)
            self.add("TP", "Terminal", t, about=True, TopologicalNode=Ref(f"node {node}"))

    def line(self, name, a, b, r, x, bch):
        z = self.kv[a] ** 2 / self.s_base
        self.add("EQ", "Line", f"route {name}", name=name, Region=Ref("subregion"))
        self.add("EQ", "ACLineSegment", name, name=name, r=r * z, x=x * z, bch=bch / z, gch=0.0,
                 Conductor__length=1.0, Equipment__EquipmentContainer=Ref(f"route {name}"),
                 ConductingEquipment__BaseVoltage=Ref(f"base {self.kv[a]}"))
        self.terminals(name, a, b)
        self.add("SSH", "ACLineSegment", name, about=True, Equipment__inService=True)

    def transformer(self, name, high, low, x, rated_mva):
        """`x` in per unit of `rated_mva`."""
        self.add("EQ", "PowerTransformer", name, name=name, isPartOfGeneratorUnit=True,
                 Equipment__EquipmentContainer=Ref(self.voltage_levels[high]))
        self.terminals(name, high, low)
        self.add("SSH", "PowerTransformer", name, about=True, Equipment__inService=True)
        for i, node in enumerate((high, low), 1):
            kv = float(self.kv[node])
            self.add("EQ", "PowerTransformerEnd", f"end {name} {i}", name=f"{name} {i}",
                     TransformerEnd__endNumber=i, TransformerEnd__Terminal=Ref(f"terminal {name} {i}"),
                     TransformerEnd__BaseVoltage=Ref(f"base {self.kv[node]}"),
                     PowerTransformer=Ref(name), ratedU=kv, ratedS=float(rated_mva), r=0.0,
                     x=x * kv**2 / rated_mva if i == 1 else 0.0, b=0.0, g=0.0,
                     connectionKind=Ref("WindingConnection.Yn" if i == 1 else "WindingConnection.D"))

    def load(self, name, node, p, q):
        self.add("EQ", "EnergyConsumer", name, name=name,
                 Equipment__EquipmentContainer=Ref(f"level {node}"))
        self.terminals(name, node)
        self.add("SSH", "EnergyConsumer", name, about=True, Equipment__inService=True, p=p, q=q)

    def held(self, name, node, v):
        """The control that holds `node` at `v` per unit, and the fields that join it."""
        self.add("EQ", "RegulatingControl", f"control {name}", name=f"{name} voltage",
                 mode=Ref("RegulatingControlModeKind.voltage"), Terminal=Ref(f"terminal {name} 1"))
        self.add("SSH", "RegulatingControl", f"control {name}", about=True, discrete=False,
                 enabled=True, targetValue=v * self.kv[node],
                 targetValueUnitMultiplier=Ref("UnitMultiplier.k"))

    def machine(self, name, node, mva, p, v, priority, slack=True, q=(-9999.0, 9999.0)):
        self.add("EQ", "ThermalGeneratingUnit", f"unit {name}", name=f"{name} unit",
                 Equipment__EquipmentContainer=Ref(self.voltage_levels[node]),
                 GeneratingUnit__minOperatingP=0.0, GeneratingUnit__maxOperatingP=float(mva),
                 GeneratingUnit__initialP=p)
        self.add("SSH", "ThermalGeneratingUnit", f"unit {name}", about=True,
                 Equipment__inService=True, GeneratingUnit__normalPF=float(slack))
        self.add("EQ", "SynchronousMachine", name, name=name,
                 Equipment__EquipmentContainer=Ref(f"level {node}"),
                 RegulatingCondEq__RegulatingControl=Ref(f"control {name}"),
                 RotatingMachine__GeneratingUnit=Ref(f"unit {name}"),
                 RotatingMachine__ratedS=float(mva), RotatingMachine__ratedU=float(self.kv[node]),
                 minQ=q[0], maxQ=q[1], type=Ref("SynchronousMachineKind.generator"))
        self.terminals(name, node)
        self.held(name, node, v)
        self.add("SSH", "SynchronousMachine", name, about=True, Equipment__inService=True,
                 RegulatingCondEq__controlEnabled=True, RotatingMachine__p=-p, RotatingMachine__q=0.0,
                 operatingMode=Ref("SynchronousMachineOperatingMode.generator"),
                 referencePriority=priority)

    def infinite_bus(self, name, node, v):
        self.add("EQ", "ExternalNetworkInjection", name, name=name,
                 Equipment__EquipmentContainer=Ref(f"level {node}"),
                 RegulatingCondEq__RegulatingControl=Ref(f"control {name}"), governorSCD=0.0,
                 minP=-99999.0, maxP=99999.0, minQ=-99999.0, maxQ=99999.0)
        self.terminals(name, node)
        self.held(name, node, v)
        self.add("SSH", "ExternalNetworkInjection", name, about=True, Equipment__inService=True,
                 RegulatingCondEq__controlEnabled=True, p=0.0, q=0.0, referencePriority=1)

    def write(self):
        folder = HERE / self.name
        folder.mkdir(exist_ok=True)
        for profile, objects in self.out.items():
            depends = [] if profile == "EQ" else ["EQ"]
            lines = [
                '<?xml version="1.0" encoding="UTF-8"?>',
                f'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:cim="{CIM}" '
                'xmlns:md="http://iec.ch/TC57/61970-552/ModelDescription/1#">',
                f'  <md:FullModel rdf:about="urn:uuid:{self.id("model " + profile)}">',
                "    <md:Model.created>2026-12-18T00:00:00Z</md:Model.created>",
                "    <md:Model.scenarioTime>2026-12-18T00:00:00Z</md:Model.scenarioTime>",
                f"    <md:Model.description>{self.name}, a test grid for dynamics</md:Model.description>",
                "    <md:Model.version>1</md:Model.version>",
                "    <md:Model.modelingAuthoritySet>https://github.com/m-mirz/gridoxide</md:Model.modelingAuthoritySet>",
                *(f"    <md:Model.profile>{uri}</md:Model.profile>" for uri in PROFILES[profile]),
                *(f'    <md:Model.DependentOn rdf:resource="urn:uuid:{self.id("model " + d)}"/>' for d in depends),
                "  </md:FullModel>",
                *objects,
                "</rdf:RDF>",
            ]
            (folder / f"{self.name}_{profile}.xml").write_text("\n".join(lines) + "\n")


def kundur13():
    m = Model("kundur13", 50.0, 100.0)
    m.node("Infinite bus", 400, "Grid")
    m.node("HT", 400, "Power station")
    m.node("LT", 24, "Power station")
    m.line("Line 1", "Infinite bus", "HT", 0.0, 0.022522, 0.0)
    m.line("Line 2", "Infinite bus", "HT", 0.0, 0.04189, 0.0)
    m.transformer("Transformer", "HT", "LT", 0.00675, 100.0)
    m.infinite_bus("External network", "Infinite bus", 0.90081)
    m.machine("SM", "LT", 2220, 1998.0, 1.0, 0)
    m.add("DY", "SynchronousMachineTimeConstantReactance", "dynamics SM", name="SM",
          DynamicsFunctionBlock__enabled=True, SynchronousMachineDynamics__SynchronousMachine=Ref("SM"),
          RotatingMachineDynamics__inertia=3.5, RotatingMachineDynamics__damping=0.0,
          RotatingMachineDynamics__statorResistance=0.003,
          RotatingMachineDynamics__statorLeakageReactance=0.15,
          RotatingMachineDynamics__saturationFactor=0.0, RotatingMachineDynamics__saturationFactor120=0.0,
          SynchronousMachineDetailed__saturationFactorQAxis=0.0,
          SynchronousMachineDetailed__saturationFactor120QAxis=0.0,
          SynchronousMachineDetailed__efdBaseRatio=1.0,
          SynchronousMachineDetailed__ifdBaseType=Ref("IfdBaseKind.ifag"),
          rotorType=Ref("RotorKind.roundRotor"), modelType=Ref("SynchronousMachineModelKind.subtransient"),
          ks=0.0, tc=0.0, xDirectSync=1.81, xDirectTrans=0.3, xDirectSubtrans=0.23,
          xQuadSync=1.76, xQuadTrans=0.65, xQuadSubtrans=0.25, tpdo=8.0, tppdo=0.03, tpqo=1.0, tppqo=0.07)
    m.write()


def two_area():
    m = Model("two_area", 60.0, 100.0)
    for i in range(1, 12):
        # A generator's 20 kV bus is in the substation of the 230 kV bus its transformer feeds.
        at = {1: 5, 2: 6, 3: 11, 4: 10}.get(i, i)
        m.node(f"Bus {i}", 20 if i <= 4 else 230, f"Substation {at}")
    short, middle, long = (0.005, 0.05, 0.02187), (0.003, 0.03, 0.00583), (0.011, 0.11, 0.1925)
    lines = [(5, 6, short)] * 2 + [(6, 7, middle)] * 3 + [(7, 8, long)] * 2 + [(8, 9, long)] * 2
    lines += [(9, 10, middle)] * 3 + [(10, 11, short)] * 2
    for k, (a, b, (r, x, bch)) in enumerate(lines, 1):
        m.line(f"Line {k}", f"Bus {a}", f"Bus {b}", r, x, bch)
    # ANDES's line reactance is on the line's own Sn, here 900 MVA.
    for k, (high, low) in enumerate([(5, 1), (6, 2), (11, 3), (10, 4)], 1):
        m.transformer(f"Transformer {k}", f"Bus {high}", f"Bus {low}", 0.15, 900.0)
    m.load("Load 7", "Bus 7", 967.0, 100.0)
    m.load("Load 9", "Bus 9", 1767.0, 100.0)
    machines = [(700.0, 1.03, 13.0), (700.0, 1.01, 13.0), (719.091, 1.03, 12.35), (700.0, 1.01, 12.35)]
    for i, (p, v, start) in enumerate(machines, 1):
        m.machine(f"G{i}", f"Bus {i}", 900, p, v, 1 if i == 3 else 0, i == 3, q=(-200.0, 474.0))
        m.add("DY", "SynchronousMachineSimplified", f"dynamics G{i}", name=f"G{i}",
              DynamicsFunctionBlock__enabled=True,
              SynchronousMachineDynamics__SynchronousMachine=Ref(f"G{i}"),
              RotatingMachineDynamics__inertia=start / 2, RotatingMachineDynamics__damping=10.0,
              RotatingMachineDynamics__statorResistance=0.0,
              # The class keeps the reactance behind which its voltage is constant here.
              RotatingMachineDynamics__statorLeakageReactance=0.3)
    m.write()


kundur13()
two_area()
