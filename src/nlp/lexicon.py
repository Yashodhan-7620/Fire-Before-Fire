"""
Domain lexicon for the NLP context extractor.

Everything the extractor "knows" about electrical / thermal risk language
lives here, so a deployment can extend or retune the vocabulary without
touching the extraction logic. Patterns run against lower-cased,
spelling-normalized text. The vocabulary is illustrative, not exhaustive
(see the patent draft, section 6.4).

Each condition has:
  label     human-readable name shown on the dashboard
  severity  1 (minor) .. 5 (active fire) -- how serious the report is on its own
  params    sensor parameters this condition would physically show up in;
            used to decide whether text *corroborates* telemetry evidence
  guidance  what an operator should check first
  patterns  regexes; the first condition to claim a span of text wins, so
            more specific conditions are listed before generic ones
"""

CONDITIONS = {
    "burning_odor": {
        "label": "Burning odor",
        "severity": 3,
        "params": ["temperature_c", "current_a"],
        "guidance": ("Inspect terminals, insulation and connected loads for overheating; "
                     "a thermal scan helps."),
        "patterns": [
            r"\b((burn\w*|scorch\w*|melt\w*|hot|fishy|plastic|rubber|electrical|acrid|chemical)\s+){1,2}"
            r"(smell|odou?r|stench)s?\b",
            r"\bsmell(s|ed|ing)?\s+(like\s+|of\s+)?(something\s+)?"
            r"(burn\w*|smok\w*|hot|plastic|rubber|melt\w*|fish\w*|scorch\w*)",
            r"\bacrid\b",
        ],
    },
    "fire": {
        "label": "Flames / fire",
        "severity": 5,
        "params": ["temperature_c", "current_a", "power_w"],
        "guidance": "Evacuate and isolate power if safe to do so; call emergency services.",
        "patterns": [
            r"\b(flames?|caught fire|on fire|fire (broke out|started)|ignit\w+|blaze)\b",
        ],
    },
    "smoke": {
        "label": "Smoke",
        "severity": 4,
        "params": ["temperature_c", "current_a", "power_w"],
        "guidance": "Isolate the circuit if safe and locate the smoke source before re-energizing.",
        "patterns": [
            r"\b(smoke|fire) (alarm|detector)s?\b",
            r"\bsmok(e|ing|ey|y)\b",
        ],
    },
    "sparking": {
        "label": "Sparking / arcing",
        "severity": 4,
        "params": ["current_a", "voltage_v"],
        "guidance": "Isolate and inspect for arcing at connections, switches and damaged insulation.",
        "patterns": [
            r"\bspark(s|ed|ing|y)?\b",
            r"\barc(s|ed|ing)\b",
            r"\b(flash(es|ed)?|popp(ing|ed)|pops?)\b",
        ],
    },
    "shock": {
        "label": "Electric shock / tingling",
        "severity": 4,
        "params": ["voltage_v", "current_a"],
        "guidance": "Stop use immediately; check earthing/grounding and insulation resistance.",
        "patterns": [
            r"\b(electric(al)? shock|got shocked|shock(ed|s)?|tingl\w*)\b",
        ],
    },
    "melting_discoloration": {
        "label": "Melting / scorch marks",
        "severity": 4,
        "params": ["temperature_c", "current_a"],
        "guidance": "Replace damaged parts; scorch marks indicate sustained overheating at that point.",
        "patterns": [
            r"\b(melt(ed|ing|s)?|scorch(ed|ing| marks?)?|char(red|ring)|discolou?r\w*|"
            r"blacken\w*|soot|burn marks?|brown(ed)? marks?)\b",
        ],
    },
    "unusual_heat": {
        "label": "Unusual heat",
        "severity": 3,
        "params": ["temperature_c"],
        "guidance": ("Inspect cooling/ventilation and look for a high-resistance joint "
                     "or overloaded component."),
        "patterns": [
            r"\b(over-?heat\w*|heat(ing)? up|heat build-?up|excessive heat|scorching|"
            r"(too|very|really|extremely|unusually|abnormally) (hot|warm)|"
            r"(hot|warm) to (the )?touch|running (hot|warm))\b",
            r"\b(hot|warm(er)?)\b",
        ],
    },
    "repeated_trips": {
        "label": "Breaker / fuse trips",
        "severity": 3,
        "params": ["current_a", "power_w"],
        "guidance": "Find the cause of the trips (overload, short or earth leakage) before resetting again.",
        "patterns": [
            r"\b(breakers?|mcbs?|rccbs?|elcbs?|rcds?|fuses?|trip switch)\b[^.;]{0,30}?"
            r"\b(trip\w*|blew|blown|blow\w*|keeps? going off|went off|goes off)",
            r"\btrip(ped|ping|s)\b",
            r"\bfuses? (blew|blown|went)\b",
        ],
    },
    "damaged_wiring": {
        "label": "Damaged wiring / insulation",
        "severity": 3,
        "params": ["current_a", "voltage_v"],
        "guidance": "Replace the damaged conductor or cord; do not tape over heat-damaged insulation.",
        "patterns": [
            r"\b(frayed|exposed|damaged|cracked|cut|nicked|brittle|bare) "
            r"(wires?|wiring|cables?|insulation|cords?|conductors?)\b",
        ],
    },
    "loose_connection": {
        "label": "Loose / poor connection",
        "severity": 3,
        "params": ["current_a", "voltage_v", "temperature_c"],
        "guidance": "De-energize and re-terminate/tighten the connection to the specified torque.",
        "patterns": [
            r"\bloose\b[^.;]{0,20}?\b(connections?|wires?|wiring|terminals?|plugs?|sockets?|lugs?|"
            r"screws?|contacts?|cables?)\b",
            r"\b(bad|poor|intermittent|faulty) (connections?|contacts?)\b",
        ],
    },
    "overload": {
        "label": "Overload",
        "severity": 3,
        "params": ["current_a", "power_w"],
        "guidance": "Reduce or redistribute the connected load; check the circuit rating.",
        "patterns": [
            r"\b(overload\w*|too many (appliances|devices|loads?|plugs)|daisy[- ]chain\w*|"
            r"heavy load|high load|drawing too much)\b",
        ],
    },
    "abnormal_noise": {
        "label": "Buzzing / crackling",
        "severity": 2,
        "params": ["current_a", "voltage_v"],
        "guidance": "Buzzing or crackling often precedes arcing -- inspect the switch, socket or panel.",
        "patterns": [
            r"\b(buzz\w*|humm\w*|hums?|crackl\w*|sizzl\w*|hiss\w*)\b",
        ],
    },
    "voltage_instability": {
        "label": "Flicker / voltage instability",
        "severity": 2,
        "params": ["voltage_v"],
        "guidance": "Check the supply and the neutral connection for voltage instability.",
        "patterns": [
            r"\b(flicker\w*|dimm\w*|lights? (dim\w*|dip\w*)|brown-?outs?|surg(e|es|ing)|"
            r"voltage (drop|dip|fluctuat|spike|surge)\w*|low voltage|high voltage)\b",
        ],
    },
    "moisture": {
        "label": "Water / moisture",
        "severity": 2,
        "params": ["current_a", "voltage_v"],
        "guidance": "Moisture near live parts raises leakage/short risk -- dry and inspect before use.",
        "patterns": [
            r"\b(water|moisture|damp\w*|leak(s|ed|ing|age)?|wet|condensation)\b",
        ],
    },
}

# Maintenance actions. Order matters (first claim wins), as for conditions.
ACTIONS = {
    "load_reduction": {
        "label": "Load reduced",
        "patterns": [
            r"\b(reduc\w* (the )?load|remov\w* (some |the )?(appliances|loads?|devices)|"
            r"unplugg?\w* (some|the|a few) (appliances|devices))\b",
        ],
    },
    "replacement": {
        "label": "Replacement",
        "patterns": [
            r"\b(replac\w*|swapp?\w*|changed|rewir\w*|"
            r"new (wires?|cables?|breakers?|fuses?|sockets?|plugs?|mcbs?|terminals?))\b",
        ],
    },
    "repair": {
        "label": "Repair",
        "patterns": [r"\b(repair\w*|fix(ed|ing|es)?|rectif\w*|serviced|servicing)\b"],
    },
    "tightening": {
        "label": "Connection tightened",
        "patterns": [r"\b(tighten\w*|re-?torqu\w*|re-?terminat\w*|secured)\b"],
    },
    "cleaning": {
        "label": "Cleaning",
        "patterns": [r"\b(clean\w*|dust(ed|ing)|vacuum\w*)\b"],
    },
    "isolation": {
        "label": "Isolated / switched off",
        "patterns": [
            r"\b(isolat\w*|switched off|turned off|shut (it )?(down|off)|disconnect\w*|"
            r"unplugg?\w*|de-?energi[sz]\w*|powered off)\b",
        ],
    },
    "reset": {
        "label": "Reset / re-energized",
        "patterns": [
            r"\b(reset\w*|switched (it )?back on|turned (it )?back on|re-?energi[sz]\w*)\b",
        ],
    },
    "inspection": {
        "label": "Inspection",
        "patterns": [
            r"\b(inspect\w*|check(ed|ing)?|examin\w*|thermal (scan|imaging)\w*|ir scan\w*|"
            r"megger\w*|tested|testing)\b",
        ],
    },
}

COMPONENT_PATTERN = (
    r"\b(distribution board|switchboard|junction box|extension (cord|board|lead)|"
    r"panel|db box|sockets?|outlets?|plugs?|breakers?|mcbs?|rccbs?|fuses?|wires?|wiring|"
    r"cables?|cords?|transformers?|motors?|fans?|heaters?|compressors?|inverters?|ups|"
    r"batter(y|ies)|chargers?|meters?|terminals?|busbars?|lugs?|contactors?|relays?|"
    r"lamps?|lights?|switch(es)?)\b"
)

# Negation cues (NegEx-style): a cue within NEGATION_WINDOW tokens before a
# mention, in the same clause, negates it ("no smoke", "did not trip").
NEGATION_CUES = {
    "no", "not", "never", "without", "none", "nothing", "neither", "nor",
    "didn't", "doesn't", "don't", "isn't", "wasn't", "weren't", "aren't",
    "haven't", "hasn't", "hadn't", "cannot", "can't", "couldn't", "won't",
    "free", "absent", "ruled", "nil", "zero",
}
NEGATION_WINDOW = 5
# Post-mention negation: "smoke was not observed", "sparking: none".
POST_NEGATION = (
    r"^\W{0,3}(\w+\s+){0,2}(not (observed|present|detected|seen|found|noticed|smelled|heard)|"
    r"absent|none|nil|ruled out)\b"
)
# Hedging cues lower certainty ("maybe a faint burning smell").
HEDGE_CUES = {
    "maybe", "possibly", "possible", "might", "may", "perhaps", "slight", "slightly",
    "faint", "mild", "mildly", "suspect", "suspected", "seems", "seemed", "think",
    "unsure", "could", "probably", "likely", "occasional", "occasionally",
}
# Words that end a negation/hedge scope inside a sentence.
SCOPE_BREAKERS = r"\b(but|however|although|though|except|yet|whereas)\b|[,;:]"

# Planned (not yet done) vs completed maintenance.
PLANNED_CUES = (
    r"\b(need(s|ed)? to|needs|should|must|will|to be|scheduled|pending|recommend\w*|"
    r"plan(ned|ning)?|request(ed)?|awaiting|tomorrow|next week|later)\b"
)
COMPLETED_CUES = r"\b(done|completed?|finished|was|were|have|has|had|already|today|yesterday)\b"

NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45,
    "few": 3, "couple": 2, "several": 4,
}

# Words the spelling normalizer may correct typos towards (e.g. "burnig").
SPELLING_VOCAB = sorted({
    "burning", "burnt", "smell", "smelled", "smelling", "odour", "odor", "smoke", "smoking",
    "sparking", "sparks", "sparked", "arcing", "overheating", "overheated", "breaker", "breakers",
    "tripped", "tripping", "loose", "connection", "connections", "flickering", "buzzing",
    "humming", "crackling", "melting", "melted", "scorched", "discolored", "discoloured",
    "insulation", "terminal", "terminals", "replaced", "repaired", "tightened", "inspected",
    "yesterday", "morning", "evening", "afternoon", "tonight", "minutes", "hours", "socket",
    "sockets", "wiring", "overload", "overloaded", "plastic", "extension", "electrical",
    "frayed", "damaged", "isolated", "disconnected", "unplugged", "switched", "cleaned",
    "earlier", "today", "moisture", "condensation",
})
