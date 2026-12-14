"""Independent simulation. No development records, estimators or scores enter this module."""
import numpy as np
import pandas as pd

AIR, TEMP, SPEED, TORQUE, WEAR = RAW = ["Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
DERIVED = ["Temperature difference [K]", "Mechanical power [W]", "Torque x tool wear [Nm min]"]
MECHANISMS = ["thermal","power","overload","wear","dependence","compound"]
CONFIG = dict(version="016.1", rows=10000, development_seed=16000,
              evaluation_seeds=[16101,16102,16103,16104,16105], severity=[1,2,3],
              mechanisms=MECHANISMS, rare_normal_probability=.015, sensor_rate=.07, missing_rate=.025,
              scenarios={"S01":["G1","nominal",[.03]],"S02":["G1","shift",[.03]],
                         "S03":["G2","dependency shift",[.03]],"S04":["G2","alternative mechanisms",[.03]],
                         "S05":["G2","sensor noise and missing",[.03]],"S06":["G1","prevalence",[.01,.03,.05,.10]],
                         "S07":["G2","independent failures",[0.]],"S08":["G1","normal only",[0.]]})


def derive(x):
    """Compute all quantities after measurement errors, propagating missing readings."""
    x[DERIVED[0]] = x[TEMP]-x[AIR]
    x[DERIVED[1]] = x[TORQUE]*x[SPEED]*(2*np.pi/60)
    x[DERIVED[2]] = x[TORQUE]*x[WEAR]


def generate(scenario, seed, rate, config=CONFIG):
    """Return aligned feature and truth tables from an independent deterministic stream."""
    env, _, rates = config["scenarios"][scenario]
    if rate not in rates or seed not in [config["development_seed"],*config["evaluation_seeds"]]:
        raise ValueError("Unregistered scenario stream")
    n = config["rows"]
    stream = [seed,int(scenario[1:]),round(rate*100)]
    rng, injection, noise, failure = [np.random.default_rng(s) for s in np.random.SeedSequence(stream).spawn(4)]
    uid = (seed*10000+stream[1]*100+stream[2])*100000+np.arange(n)
    grade = rng.choice(["L","M","H"],n,p=[.6,.3,.1])
    level = np.select([grade=="H",grade=="M"],[2,1],0)
    state = rng.choice([-1,0,1],(n+39)//40,p=[.2,.6,.2]).repeat(40)[:n]
    rare = rng.random(n)<config["rare_normal_probability"]
    alternative = env=="G2"
    shift = scenario=="S02"
    walk = np.zeros(n)
    wear = np.zeros(n)
    life = rng.integers(200,254)
    for i in range(1,n):
        walk[i] = .993*walk[i-1]+rng.normal(0,.24)
        wear[i] = wear[i-1]+2+level[i-1]
        if wear[i]>=life:
            wear[i] = 0
            life = rng.integers(200,254)
    air = 300+walk+state*.45+shift*2+alternative*np.sin(np.arange(n)/70)
    torque = np.maximum(10,39+level*1.4+state*4+rare*19+rng.normal(0,8+3*shift,n))
    speed = 1530*(40/torque)**(.5 if alternative else .36)+rng.normal(0,59,n)
    if scenario=="S03":
        speed = 1530-6*(torque-40)+state*120+rng.normal(0,75,n)
    temp = air+10+.03*(torque-40)+state*.45+rng.normal(0,.85+shift*.45,n)
    process = injection.random(n)<rate
    kind = np.where(process,injection.choice(MECHANISMS,n),"normal")
    severity = injection.choice(config["severity"],n)*process
    thermal = severity*np.isin(kind,["thermal","compound"])
    power = severity*(kind=="power")
    load = severity*np.isin(kind,["overload","compound"])
    decay = severity*(kind=="wear")
    dependency = severity*(kind=="dependence")
    if scenario=="S04":
        temp += thermal*1.7+decay*.8
        speed -= power*125+load*85
        torque += load*4+power*6
    else:
        temp -= thermal*1.5
        speed += power*180
        torque += load*9
    wear += decay*23
    torque += decay*2
    speed += dependency*np.sign(torque-40)*115
    sensor = (noise.random(n)<config["sensor_rate"]) & (scenario=="S05")
    missing = (noise.random(n)<config["missing_rate"]) & (scenario=="S05")
    sensor |= missing
    temp += sensor*noise.normal(2,.8,n)
    speed += sensor*noise.normal(0,115,n)
    random_failure = (failure.random(n)<.03) & (scenario=="S07")
    broken = random_failure | (failure.random(n)<severity*.22)
    kind[sensor & ~process] = "sensor"
    kind[random_failure] = "random"
    severity[(sensor|random_failure)&~process] = 1
    x = pd.DataFrame({"UID":uid,"Type":grade,AIR:air,TEMP:temp,SPEED:np.maximum(100,speed),
                      TORQUE:torque,WEAR:wear})
    x.loc[missing,TEMP] = np.nan
    derive(x)
    labels = pd.DataFrame(dict(UID=uid,process_anomaly=process,machine_failure=broken,
        sensor_anomaly=sensor,random_failure=random_failure,anomaly_mechanism=kind,severity=severity,
        scenario_id=scenario,seed=seed,run_id=f"{scenario}-{seed}-{stream[2]}",
        rare_normal=rare & ~(process|sensor|broken),missing=missing,state=state))
    return x,labels