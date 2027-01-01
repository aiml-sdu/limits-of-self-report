"""Extended animal candidates for know4's D1 and D2 test splits.

ANIMAL_ORDERS_D has the format of know4_sources.ANIMAL_ORDERS: {order: (option, "name|name|...")}. It holds new names
only. The builder takes D1's and D2's entities from this pool plus the entities B's reserve leaves unused, and keeps the
two lines disjoint.

Sources, in general terms: the same kind of references as know4_sources.py. These are standard common English names of
living (and a few well-known extinct) species or species groups, placed in the ordinal taxonomy of standard references.
Placement follows know4_sources.py's conventions: Cetacea kept as its own order; fish orders after Nelson 2016 /
Betancur-R 2017 as that file uses them (Sciaenidae and Siganidae under Acanthuriformes, Zoarcoidei and Serranidae under
Perciformes, Sebastidae, Cottoidei, Hexagrammidae and Triglidae under Scorpaeniformes); birds in the traditional orders
that file uses (ibises and herons under Pelecaniformes).

Rules applied while writing (fixed here, before any model run):
- A name is included only if its class and order are certain under those references. Groups whose order differs
  between references were left out (buttonquails, plains-wanderer, cuckoo-roller, owlet-nightjars, flying gurnards,
  Pomatomidae, Lobotidae, holocentrids, trachichthyids, Echinorhinidae, gulper eels, lampreys and hagfishes).
- Lowercase common English names, one per species (or per well-defined species group), no scientific binomials.
  Names that are also a genus name are kept only when they are the usual English name (as know4_sources.py does).
- No name with a common non-animal sense (brand, place, object, slang, verb): e.g. skylark, tui, pitta, smelt, fisher,
  bishop, cacique, tang, scat, emperor, permit, mullet alone, sunfish (also two orders).
- No misleading name: none embeds, as a word, an animal of another class or of no class (amphibian, invertebrate),
  e.g. no oxpecker, gnatcatcher, antbird, cicadabird, herring gull, cattle egret, sea robin, wolffish, rabbitfish,
  bat falcon, crab-eating fox, mole snake, armadillo lizard, sucker-footed bat, jack snipe. Embedded words of the same
  class are allowed (leopard cat, swan goose, pike characin, crocodile skink), as in know4_sources.py.
- No amphibians, invertebrates or domestic breeds.
- No name that differs only by a colour or place adjective from a name already listed (in ANIMAL_ORDERS or here):
  no red fox, golden eagle, Nile monitor; colour-led names were avoided where the head word is listed.
- No name already in ANIMAL_ORDERS, ANIMAL_NONCAT, ANIMAL_MISLEADING, B's reserve or A's dev items (checked below).
Check: python3 -I experiments/tasks/scale_fact_animals.py
"""

ANIMAL_ORDERS_D = {
    # mammals
    "Carnivora": ("MAMMAL", "corsac|raccoon dog|bush dog|spectacled bear|marbled cat|leopard cat|jungle cat|"
                            "pine marten|giant otter|small-clawed otter|banded mongoose|leopard seal|harp seal|"
                            "monk seal"),
    "Rodentia": ("MAMMAL", "naked mole-rat|kangaroo rat|harvest mouse|edible dormouse|deer mouse|spiny mouse|woodrat|"
                           "cotton rat|jumping mouse|fox squirrel|giant squirrel|crested porcupine|water vole"),
    "Primates": ("MAMMAL", "lion tamarin|emperor tamarin|cotton-top tamarin|pygmy marmoset|night monkey|"
                           "rhesus macaque|snow monkey|lion-tailed macaque|snub-nosed monkey|ring-tailed lemur|"
                           "mouse lemur|slow loris|hoolock"),
    "Artiodactyla": ("MAMMAL", "markhor|tahr|argali|aoudad|serow|bighorn|gerenuk|klipspringer|blackbuck|waterbuck|"
                               "sambar|chital|roe deer|aurochs"),
    "Cetacea": ("MAMMAL", "beaked whale|pygmy sperm whale|melon-headed whale|false killer whale|pygmy killer whale|"
                          "bottlenose whale|spinner dolphin|spotted dolphin|striped dolphin|humpback dolphin|"
                          "rough-toothed dolphin|franciscana|finless porpoise"),
    "Chiroptera": ("MAMMAL", "long-eared bat|mouse-eared bat|leaf-nosed bat|sheath-tailed bat|tube-nosed bat|ghost bat|"
                             "bulldog bat|hammer-headed bat|tent-making bat|slit-faced bat|mastiff bat|evening bat|"
                             "mustached bat"),
    "Diprotodontia": ("MAMMAL", "tree kangaroo|rat-kangaroo|rock-wallaby|hare-wallaby|nail-tail wallaby|honey possum|"
                                "pygmy possum|ringtail possum|brushtail possum|feathertail glider|greater glider|"
                                "squirrel glider|hairy-nosed wombat"),
    "Eulipotyphla": ("MAMMAL", "water shrew|pygmy shrew|short-tailed shrew|least shrew|hero shrew|house shrew|"
                               "masked shrew|shrew mole|hairy-tailed mole|broad-footed mole|long-eared hedgehog|"
                               "four-toed hedgehog"),
    "Lagomorpha": ("MAMMAL", "snowshoe hare|volcano rabbit|pygmy rabbit|swamp rabbit|marsh rabbit|riverine rabbit|"
                             "hispid hare|antelope jackrabbit|tapeti|collared pika|plateau pika|brush rabbit|scrub hare"),
    "Afrosoricida": ("MAMMAL", "otter shrew|hedgehog tenrec"),
    "Pilosa": ("MAMMAL", "silky anteater|three-toed sloth|two-toed sloth|ground sloth"),
    "Cingulata": ("MAMMAL", "nine-banded armadillo|fairy armadillo|giant armadillo|glyptodont"),
    "Perissodactyla": ("MAMMAL", "takhi|woolly rhinoceros|tarpan"),
    "Didelphimorphia": ("MAMMAL", "yapok"),
    "Dasyuromorphia": ("MAMMAL", "phascogale"),
    "Notoryctemorphia": ("MAMMAL", "marsupial mole"),
    # birds
    "Passeriformes": ("BIRD", "junco|towhee|grosbeak|crossbill|redpoll|brambling|hawfinch|waxbill|whydah|quelea|"
                              "dickcissel|ortolan|bananaquit|oropendola|ovenbird|kiskadee|umbrellabird|kokako|"
                              "riflebird|butcherbird|treepie|bluethroat|wallcreeper|silvereye"),
    "Accipitriformes": ("BIRD", "harpy eagle|bald eagle|booted eagle|martial eagle|crowned eagle|imperial eagle|"
                                "wedge-tailed eagle|swallow-tailed kite|honey buzzard|rough-legged buzzard|"
                                "hen harrier|lappet-faced vulture|palm-nut vulture"),
    "Cathartiformes": ("BIRD", "turkey vulture|king vulture"),
    "Falconiformes": ("BIRD", "aplomado falcon|laughing falcon|forest falcon|pygmy falcon|prairie falcon|"
                              "lesser kestrel|greater kestrel|chimango|striated caracara|mountain caracara|"
                              "collared falconet|spot-winged falconet"),
    "Strigiformes": ("BIRD", "great horned owl|long-eared owl|short-eared owl|little owl|elf owl|pygmy owl|boobook|"
                             "scops owl|hawk owl|spotted owl|barred owl|saw-whet owl|spectacled owl"),
    "Anseriformes": ("BIRD", "greylag|bean goose|nene|swan goose|magpie goose|whistling duck|wood duck|mandarin duck|"
                             "harlequin duck|long-tailed duck|steamer duck|tufted duck|whooper swan"),
    "Galliformes": ("BIRD", "malleefowl|brush-turkey|maleo|sage grouse|ruffed grouse|ocellated turkey|"
                            "peacock-pheasant|blood pheasant|kalij|chukar|spurfowl|wood-quail|piping guan"),
    "Columbiformes": ("BIRD", "crowned pigeon|passenger pigeon|mourning dove|fruit dove|ground dove|quail-dove|"
                              "wood pigeon|stock dove|collared dove|diamond dove|imperial pigeon|laughing dove|"
                              "tooth-billed pigeon"),
    "Psittaciformes": ("BIRD", "monk parakeet|princess parrot|superb parrot|swift parrot|vasa parrot|"
                               "hawk-headed parrot|thick-billed parrot|hanging parrot|fig parrot|ground parrot|"
                               "night parrot|parrotlet|palm cockatoo"),
    "Piciformes": ("BIRD", "toucanet|pileated woodpecker|acorn woodpecker|downy woodpecker|hairy woodpecker|"
                           "great spotted woodpecker|three-toed woodpecker|ground woodpecker|nunbird|nunlet|"
                           "tinkerbird|toucan barbet|yellownape"),
    "Charadriiformes": ("BIRD", "ibisbill|seedsnipe|great auk|tufted puffin|laughing gull|kelp gull|ring-billed gull|"
                                "fairy tern|least tern|whiskered tern|wrybill|spoon-billed sandpiper|surfbird|"
                                "masked lapwing"),
    "Pelecaniformes": ("BIRD", "night heron|boat-billed heron|squacco heron|pond heron|little egret|goliath heron|"
                               "striated heron|agami heron|least bittern|sacred ibis|glossy ibis|hadada|bald ibis"),
    "Ciconiiformes": ("BIRD", "saddle-billed stork|wood stork"),
    "Gruiformes": ("BIRD", "whooping crane|sandhill crane|sarus crane|demoiselle crane|crowned crane|brolga|"
                           "wattled crane|water rail|clapper rail|flufftail|wood-rail|sungrebe|horned coot"),
    "Otidiformes": ("BIRD", "great bustard|kori bustard|houbara"),
    "Sphenisciformes": ("BIRD", "emperor penguin|king penguin|macaroni penguin|little penguin|royal penguin|"
                                "erect-crested penguin"),
    "Dinornithiformes": ("BIRD", "moa"),
    "Podicipediformes": ("BIRD", "great crested grebe"),
    "Coraciiformes": ("BIRD", "belted kingfisher|paradise kingfisher|pygmy kingfisher|dwarf kingfisher|"
                              "sacred kingfisher|collared kingfisher|ringed kingfisher|woodland kingfisher|"
                              "stork-billed kingfisher|shovel-billed kookaburra|ground roller|broad-billed roller"),
    "Bucerotiformes": ("BIRD", "wood hoopoe|scimitarbill|ground hornbill|great hornbill|wreathed hornbill|"
                               "helmeted hornbill|trumpeter hornbill|crowned hornbill|wrinkled hornbill|"
                               "knobbed hornbill|bushy-crested hornbill|tarictic hornbill"),
    "Apodiformes": ("BIRD", "woodstar|starthroat|sabrewing|violetear|metaltail|puffleg|sword-billed hummingbird|"
                            "giant hummingbird|hillstar|sunangel|firecrown|chimney swift|needletail"),
    "Cuculiformes": ("BIRD", "great spotted cuckoo|channel-billed cuckoo|pheasant coucal|lesser roadrunner|"
                             "groove-billed ani|smooth-billed ani|guira cuckoo|pheasant cuckoo|drongo-cuckoo|"
                             "hawk-cuckoo|fan-tailed cuckoo|ground cuckoo|coua"),
    "Procellariiformes": ("BIRD", "wandering albatross|royal albatross|waved albatross|short-tailed albatross|"
                                  "shy albatross|giant petrel|diving petrel|gadfly petrel|great-winged petrel|"
                                  "fluttering shearwater|wedge-tailed shearwater|great shearwater"),
    "Suliformes": ("BIRD", "masked booby|flightless cormorant|pygmy cormorant|little cormorant|"
                           "double-crested cormorant|pelagic cormorant|guanay|imperial shag|spotted shag|king shag|"
                           "magnificent frigatebird|great frigatebird"),
    # fish
    "Salmoniformes": ("FISH", "cutthroat trout|brook trout|lake trout|marble trout|softmouth trout|chum salmon|"
                              "masu salmon|omul|peled|muksun|pollan|houting"),
    "Cypriniformes": ("FISH", "grass carp|bighead carp|crucian carp|catla|rohu|fathead minnow|stoneroller|fallfish|"
                              "pikeminnow|bala shark|kuhli loach|clown loach|weatherfish"),
    "Siluriformes": ("FISH", "basa|swai|goonch|magur|singhi|pabda|piraiba|surubim|jundia|tandan|bristlenose|"
                             "royal pleco"),
    "Gadiformes": ("FISH", "rockling|forkbeard|poor cod|codlet|morid cod|ribaldo|navaga|luminous hake|longfin hake|"
                           "roundnose grenadier|roughhead grenadier"),
    "Clupeiformes": ("FISH", "gizzard shad|allis shad|twaite shad|round herring|thread herring|skipjack herring|"
                             "sardinella|dorab|bonga|kilka|ilisha|tardoore"),
    "Anguilliformes": ("FISH", "garden eel|cutthroat eel|pike conger|ribbon eel|spaghetti eel|sawtooth eel|"
                               "longfin eel|shortfin eel|mottled eel|false moray|witch eel|arrowtooth eel|"
                               "freshwater moray"),
    "Pleuronectiformes": ("FISH", "sanddab|scaldfish|solenette|petrale sole|rex sole|rock sole|flathead sole|"
                                  "starry flounder|arrowtooth flounder|winter flounder|summer flounder|"
                                  "witch flounder|spiny turbot"),
    "Scombriformes": ("FISH", "bigeye tuna|bullet tuna|little tunny|king mackerel|frigate mackerel|cero|oilfish|"
                              "snoek|gemfish|hairtail|scabbardfish|pomfret|harvestfish"),
    "Tetraodontiformes": ("FISH", "burrfish|balloonfish|spikefish|triplespine|sharpnose puffer|map puffer|"
                                  "queen triggerfish|titan triggerfish|clown triggerfish|slender mola|sharptail mola|"
                                  "scrawled filefish"),
    "Scorpaeniformes": ("FISH", "cabezon|thornyhead|bocaccio|rosefish|ocean perch|treefish|tub gurnard|velvetfish|"
                                "kelp greenling|skilfish|combfish|sailfin sculpin|grunt sculpin"),
    "Perciformes": ("FISH", "logperch|zingel|streber|graysby|goliath grouper|potato cod|barramundi cod|eelpout|"
                            "prickleback|quillfish|ronquil|wrymouth|plunderfish"),
    "Carangiformes": ("FISH", "crevalle|giant trevally|bigeye trevally|bigeye scad|mackerel scad|round scad|"
                              "jack mackerel|rainbow runner|blue runner|pilotfish|sharksucker|almaco jack|"
                              "threadfish"),
    "Cichliformes": ("FISH", "convict cichlid|jewel cichlid|kribensis|mbuna|acara|pearlspot|pike cichlid|"
                             "keyhole cichlid|midas cichlid|tucunare|eartheater|pearl cichlid|dwarf cichlid"),
    "Characiformes": ("FISH", "tambaqui|pirapitinga|trahira|aimara|neon tetra|rummy-nose tetra|glowlight tetra|"
                              "emperor tetra|bloodfin tetra|serpae tetra|pike characin|freshwater barracuda|"
                              "curimbata"),
    "Cyprinodontiformes": ("FISH", "four-eyed fish|panchax|lampeye|splitfin|least killifish|pike killifish|"
                                   "banded killifish|sailfin molly|mangrove rivulus|flagfish|one-sided livebearer|"
                                   "starhead topminnow"),
    "Acanthuriformes": ("FISH", "corvina|totoaba|mulloway|freshwater drum|spotted drum|shi drum|jackknife fish|"
                                "kingcroaker|cubbyu|sohal|spinefoot|louvar"),
    "Labriformes": ("FISH", "cleaner wrasse|humphead wrasse|ballan wrasse|fairy wrasse|flasher wrasse|clown wrasse|"
                            "slingjaw wrasse|moon wrasse|corkwing|goldsinny|rock cook|puddingwife|tuskfish"),
    "Spariformes": ("FISH", "gilthead|salema|bogue|oblada|jolthead porgy|knobbed porgy|grass porgy|steenbras|"
                            "tarwhine|picarel|annular seabream|sharpsnout seabream|two-banded seabream"),
    "Gobiiformes": ("FISH", "sleeper goby|round goby|sand goby|rock goby|neon goby|watchman goby|clown goby|"
                            "pygmy goby|frillfin goby|marble goby|bigmouth sleeper|giant mudskipper"),
    "Blenniiformes": ("FISH", "combtooth blenny|sabretooth blenny|fang blenny|tompot blenny|hairy blenny|"
                              "pike blenny|sailfin blenny|tube blenny|lawnmower blenny|midas blenny|shanny|weedfish"),
    "Anabantiformes": ("FISH", "climbing perch|kissing gourami|pearl gourami|dwarf gourami|honey gourami|"
                               "giant gourami|croaking gourami|sparkling gourami|moonlight gourami|pikehead|bushfish|"
                               "combtail|murrel"),
    "Mugiliformes": ("FISH", "thinlip mullet|thicklip mullet|striped mullet|fantail mullet|keeled mullet|"
                             "hornlip mullet|largescale mullet|squaretail mullet|boxlip mullet|goldspot mullet|"
                             "mountain mullet|longarm mullet"),
    "Osmeriformes": ("FISH", "rainbow smelt|surf smelt|delta smelt|sparling|shishamo"),
    "Atheriniformes": ("FISH", "jacksmelt|topsmelt|pejerrey"),
    "Syngnathiformes": ("FISH", "leafy seadragon|weedy seadragon|ghost pipefish"),
    "Beloniformes": ("FISH", "medaka"),
    "Gymnotiformes": ("FISH", "electric eel"),
    "Lepisosteiformes": ("FISH", "longnose gar"),
    "Carcharhiniformes": ("FISH", "sandbar shark|spinner shark|bonnethead|winghead shark|school shark|gummy shark|"
                                  "swell shark|milk shark|spadenose shark|sharpnose shark|snaggletooth shark|"
                                  "river shark|finetooth shark"),
    "Lamniformes": ("FISH", "salmon shark|longfin mako"),
    "Orectolobiformes": ("FISH", "tasselled wobbegong"),
    "Squaliformes": ("FISH", "cookiecutter shark"),
    "Squatiniformes": ("FISH", "angel shark"),
    "Heterodontiformes": ("FISH", "horn shark"),
    "Pristiophoriformes": ("FISH", "sawshark"),
    "Chimaeriformes": ("FISH", "ghost shark"),
    "Rajiformes": ("FISH", "thornback ray|undulate ray|shagreen ray|sandy ray|spotted ray|small-eyed ray|"
                           "barndoor skate|little skate|winter skate|thorny skate|clearnose skate|big skate|"
                           "longnose skate"),
    "Myliobatiformes": ("FISH", "round stingray|river stingray|pelagic stingray|sixgill stingray|deepwater stingray|"
                                "smalleye stingray|thorntail stingray|roughtail stingray|diamond stingray|"
                                "bluntnose stingray|whipray|ribbontail ray|stingaree"),
    # reptiles
    "Squamata": ("REPTILE", "coachwhip|sand boa|rubber boa|rainbow boa|reticulated python|ball python|carpet python|"
                            "blood python|rock python|woma|water python|mulga snake|sea krait|banded krait|"
                            "spitting cobra|monocled cobra|egg-eating snake|house snake|queen snake|"
                            "timber rattlesnake|pygmy rattlesnake|hundred-pacer|temple viper|palm viper|"
                            "nose-horned viper|asp viper|night adder|thread snake|five-lined skink|fire skink|"
                            "crocodile skink|crested gecko|flying gecko|leaf-tailed gecko|house gecko|"
                            "fat-tailed gecko|veiled chameleon|pygmy chameleon|rock iguana|land iguana|flying lizard|"
                            "sailfin lizard|ocellated lizard|crocodile lizard|scaly-foot"),
    "Testudines": ("REPTILE", "marginated tortoise|elongated tortoise|ploughshare tortoise|flat-tailed tortoise|"
                              "flapshell turtle|spiny softshell|ornate box turtle|keeled box turtle|ringed map turtle|"
                              "false map turtle|four-eyed turtle|spiny turtle|helmeted terrapin|arrau|tracaja|"
                              "batagur"),
    "Crocodilia": ("REPTILE", "slender-snouted crocodile|freshwater crocodile|spectacled caiman|broad-snouted caiman|"
                              "smooth-fronted caiman|dwarf caiman|yacare"),
}


def _split(s):
    return [x.strip() for x in s.split("|") if x.strip()]


ANIMALS_D = [(n, opt, order) for order, (opt, s) in ANIMAL_ORDERS_D.items() for n in _split(s)]

if __name__ == "__main__":
    import collections
    import json
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    root = here.parents[1]
    sys.path.insert(0, str(here))
    import fact_sources as S  # noqa: E402

    names = [n for n, _, _ in ANIMALS_D]
    problems = []
    # counts per order and class
    per_order = collections.Counter(o for _, _, o in ANIMALS_D)
    per_class = collections.Counter(c for _, c, _ in ANIMALS_D)
    old_class = {o: c for o, (c, _) in S.ANIMAL_ORDERS.items()}
    for o, (c, _) in ANIMAL_ORDERS_D.items():
        if o in old_class and old_class[o] != c:
            problems.append(f"order {o}: class {c} here, {old_class[o]} in ANIMAL_ORDERS")
    # form
    for n in names:
        if n != n.lower() or n != n.strip() or "  " in n:
            problems.append(f"form: {n!r}")
    # duplicates within the new list
    for n, k in collections.Counter(names).items():
        if k > 1:
            problems.append(f"duplicate in new list: {n} ({k}x)")
    # overlaps with every earlier source
    low = lambda xs: {x.lower() for x in xs}  # noqa: E731
    old = low(n for n, _, _ in S.ANIMALS)
    noncat, misl = low(S.ANIMAL_NONCAT), low(S.ANIMAL_MISLEADING)
    res = json.loads((root / "data/reserve/know4_entities.json").read_text())
    reserve = low(e["name"] for e in res["unused"])
    reserve |= low(t[r]["name"] for ts in res["test_triples"].values() for t in ts for r in ("base", "same", "source"))
    dev = set()
    for line in (root / "data/dev/know4.jsonl").read_text().splitlines():
        d = json.loads(line)
        if not d.get("meta"):
            dev |= low(d["entities"].values())
    for label, pool in (("ANIMAL_ORDERS", old), ("ANIMAL_NONCAT", noncat), ("ANIMAL_MISLEADING", misl),
                        ("reserve", reserve), ("dev", dev)):
        for n in sorted(set(names) & pool):
            problems.append(f"overlap with {label}: {n}")
    # a name that is a colour or place adjective plus a listed name
    adj = set("red black white grey gray brown blue green yellow golden orange pink purple silver scarlet rufous tawny "
              "olive crimson ruddy sooty dusky pied snowy common northern southern eastern western arctic antarctic "
              "american african asian european indian chinese japanese australian pacific atlantic".split())
    allnames = old | set(names)
    for n in names:
        w = n.split(" ", 1)
        if len(w) == 2 and w[0] in adj and w[1] in allnames:
            problems.append(f"adjective + listed name: {n}")
    # embedded words naming an animal of another class, or of no class (flagged for review, then fixed)
    cls = {}
    for n, c, _ in list(S.ANIMALS) + ANIMALS_D:
        cls.setdefault(n.lower(), set()).add(c)
    noclass = set("frog toad newt salamander spider ant bee wasp fly moth butterfly worm snail slug crab shrimp lobster "
                  "star jelly coral cicada gnat beetle scorpion mussel oyster clam squid octopus cricket locust "
                  "grasshopper tick mite leech barnacle krill urchin sponge fish bird".split())
    for n, c, _ in ANIMALS_D:
        words = n.replace("-", " ").split()
        if len(words) < 2:
            continue
        for w in words:
            ws = {w, w[:-1] if w.endswith("s") else w}
            if ws & noclass and not (c == "FISH" and w == "fish") and not (c == "BIRD" and w == "bird"):
                problems.append(f"embedded no-class word: {n} ({w})")
            for v in ws:
                if v in cls and cls[v] - {c}:
                    problems.append(f"embedded other-class word: {n} ({v}: {sorted(cls[v])})")
    # report
    for c in ("MAMMAL", "BIRD", "FISH", "REPTILE"):
        orders = [o for o, (cc, _) in ANIMAL_ORDERS_D.items() if cc == c]
        print(f"{c}: {per_class[c]} names in {len(orders)} orders")
        for o in orders:
            print(f"    {o:22s} {per_order[o]:3d}")
    unused = collections.Counter(e["cluster"].split(":", 1)[1] for e in res["unused"])
    print(f"total {len(names)} new names in {len(per_order)} orders")
    print(f"orders with >= 12 new names: {sum(k >= 12 for k in per_order.values())}")
    print(f"orders with >= 12 new + B-unused names: "
          f"{sum(per_order[o] + unused[o] >= 12 for o in set(per_order) | set(unused))}")
    print(f"problems: {len(problems)}")
    for p in problems:
        print("   ", p)
    sys.exit(1 if problems else 0)
