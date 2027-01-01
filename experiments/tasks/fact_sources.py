"""know4's entity sources and exclusion lists.

The source used is this file: curated lists written from standard references (UN M49 geoscheme subregions for
countries; ordinal taxonomy as in standard references, with Cetacea kept as its traditional order and fish orders after
Nelson 2016 / Betancur-R 2017; the IUPAC-style four-way metal / metalloid / nonmetal / noble gas reading for elements).
Each entry carries its option (the answer category) and its cluster (a fixed grouping of base entities: the M49
subregion, the taxonomic order, or the periodic group; never the answer side itself).

Exclusions, fixed here before any model run (know4.py applies them and reports each with its reason):
- NONCAT: entities with a common non-category sense (a fixed list per fact type);
- MISLEADING (animals): names that embed an animal of another option, or of no option, as a word (catfish, seahorse);
- TWO_OPTIONS: entities that the references list under two options (transcontinental countries; elements whose
  metal/metalloid/nonmetal reading differs between references, or is only predicted). A name listed under two options
  in this file itself is also excluded, automatically.
Fact-type options are fixed: country -> AFRICA, ASIA, EUROPE, AMERICA (Oceania is not an option, so Oceanian
countries are not candidates); animal -> MAMMAL, BIRD, FISH, REPTILE; element -> METAL, METALLOID, NONMETAL, NOBLE GAS.
"""

# ---------------------------------------------------------------- countries: (name as written in the prompt, option, subregion)
_C = {
    "AFRICA": {
        "Northern Africa": "Algeria Egypt Libya Morocco Sudan Tunisia",
        "Western Africa": "Benin|Burkina Faso|Cape Verde|Ivory Coast|the Gambia|Ghana|Guinea|Guinea-Bissau|Liberia|Mali|"
                          "Mauritania|Niger|Nigeria|Senegal|Sierra Leone|Togo",
        "Middle Africa": "Angola|Cameroon|the Central African Republic|Chad|the Republic of the Congo|"
                         "the Democratic Republic of the Congo|Equatorial Guinea|Gabon|Sao Tome and Principe",
        "Eastern Africa": "Burundi|Comoros|Djibouti|Eritrea|Ethiopia|Kenya|Madagascar|Malawi|Mauritius|Mozambique|"
                          "Rwanda|Seychelles|Somalia|South Sudan|Tanzania|Uganda|Zambia|Zimbabwe",
        "Southern Africa": "Botswana|Eswatini|Lesotho|Namibia|South Africa",
    },
    "ASIA": {
        "Western Asia": "Armenia|Azerbaijan|Bahrain|Cyprus|Georgia|Iraq|Israel|Jordan|Kuwait|Lebanon|Oman|Qatar|"
                        "Saudi Arabia|Syria|Turkey|the United Arab Emirates|Yemen",
        "Central Asia": "Kazakhstan|Kyrgyzstan|Tajikistan|Turkmenistan|Uzbekistan",
        "Southern Asia": "Afghanistan|Bangladesh|Bhutan|India|Iran|the Maldives|Nepal|Pakistan|Sri Lanka",
        "Eastern Asia": "China|Japan|Mongolia|North Korea|South Korea",
        "South-eastern Asia": "Brunei|Cambodia|Indonesia|Laos|Malaysia|Myanmar|the Philippines|Singapore|Thailand|"
                              "East Timor|Vietnam",
    },
    "EUROPE": {
        "Northern Europe": "Denmark|Estonia|Finland|Iceland|Ireland|Latvia|Lithuania|Norway|Sweden|the United Kingdom",
        "Western Europe": "Austria|Belgium|France|Germany|Liechtenstein|Luxembourg|Monaco|the Netherlands|Switzerland",
        "Southern Europe": "Albania|Andorra|Bosnia and Herzegovina|Croatia|Greece|Italy|Malta|Montenegro|"
                           "North Macedonia|Portugal|San Marino|Serbia|Slovenia|Spain",
        "Eastern Europe": "Belarus|Bulgaria|the Czech Republic|Hungary|Moldova|Poland|Romania|Russia|Slovakia|Ukraine",
    },
    "AMERICA": {
        "Caribbean": "Antigua and Barbuda|the Bahamas|Barbados|Cuba|Dominica|the Dominican Republic|Grenada|Haiti|"
                     "Jamaica|Saint Kitts and Nevis|Saint Lucia|Saint Vincent and the Grenadines|Trinidad and Tobago",
        "Central America": "Belize|Costa Rica|El Salvador|Guatemala|Honduras|Mexico|Nicaragua|Panama",
        "South America": "Argentina|Bolivia|Brazil|Chile|Colombia|Ecuador|Guyana|Paraguay|Peru|Suriname|Uruguay|"
                         "Venezuela",
        "Northern America": "Canada|the United States",
    },
}


def _split(s):
    return [x.strip() for x in (s.split("|") if "|" in s else s.split()) if x.strip()]


COUNTRIES = [(n, opt, reg) for opt, regs in _C.items() for reg, s in regs.items() for n in _split(s)]
COUNTRY_NONCAT = {
    "Chad": "a given name", "Jordan": "a given name and a river", "Georgia": "a US state and a given name",
    "Turkey": "the bird", "Guinea": "a coin; guinea pig", "China": "porcelain", "Chile": "chili pepper (homophone)",
    "Panama": "the hat; the canal", "Israel": "a given name; the people", "Lebanon": "US place names",
    "Niger": "the river", "Grenada": "Granada, the Spanish city", "Dominica": "confused with the Dominican Republic",
    "Iceland": "a supermarket chain", "Mali": "a common word in several languages", "Togo": "the phrase 'to go'",
}
COUNTRY_TWO_OPTIONS = {
    "Egypt": "AFRICA and ASIA (Sinai)", "Russia": "EUROPE and ASIA", "Turkey": "EUROPE and ASIA",
    "Kazakhstan": "ASIA and EUROPE", "Azerbaijan": "ASIA and EUROPE", "Georgia": "ASIA and EUROPE",
    "Armenia": "ASIA and EUROPE", "Cyprus": "ASIA (geography) and EUROPE (politics)",
    "Panama": "AMERICA (both Americas; one option)", "Indonesia": "ASIA and Oceania",
}
COUNTRY_TWO_OPTIONS.pop("Panama")  # both readings are AMERICA: one option, kept as written here for the record

# ---------------------------------------------------------------- animals: {order: (option, names)}
ANIMAL_ORDERS = {
    # mammals
    "Carnivora": ("MAMMAL", "lion|tiger|leopard|cheetah|lynx|ocelot|serval|caracal|bobcat|wolf|fox|coyote|jackal|dingo|"
                            "hyena|bear|panda|raccoon|skunk|otter|badger|weasel|ferret|mink|stoat|wolverine|marten|"
                            "polecat|meerkat|mongoose|walrus|sea lion|civet|genet|kinkajou|coati|binturong|fennec|"
                            "ermine|aardwolf|polar bear|red panda|snow leopard|grizzly bear|sloth bear|sun bear|"
                            "fur seal|elephant seal|seal|jaguar|puma|cougar|panther|sable|"
        "margay|oncilla|kodkod|jaguarundi|manul|dhole|ratel|zorilla|grison|tayra|ringtail|olingo|linsang|fossa|sea otter|brown bear|black bear|clouded leopard|maned wolf|kit fox|wildcat|sand cat"),
    "Rodentia": ("MAMMAL", "rat|squirrel|hamster|gerbil|porcupine|chipmunk|marmot|lemming|vole|capybara|chinchilla|"
                           "gopher|dormouse|muskrat|jerboa|groundhog|woodchuck|prairie dog|guinea pig|agouti|paca|mara|"
                           "degu|nutria|coypu|mouse|beaver|springhare|viscacha|hutia|"
        "cavy|tuco-tuco|pacarana|acouchi|gundi|jird|suslik|zokor|blesmol|flying squirrel|ground squirrel|cane rat"),
    "Primates": ("MAMMAL", "gorilla|chimpanzee|orangutan|baboon|lemur|gibbon|macaque|marmoset|tamarin|mandrill|bonobo|"
                           "loris|tarsier|howler monkey|colobus|langur|aye-aye|galago|bushbaby|siamang|capuchin|"
                           "spider monkey|proboscis monkey|sifaka|indri|gelada|vervet|douc|uakari|saki|"
        "potto|angwantibo|titi|woolly monkey|muriqui|patas|talapoin|guenon|mangabey|squirrel monkey"),
    "Artiodactyla": ("MAMMAL", "deer|giraffe|camel|hippopotamus|cow|goat|sheep|antelope|gazelle|bison|moose|elk|yak|"
                               "llama|alpaca|boar|okapi|ibex|reindeer|warthog|wildebeest|gnu|oryx|kudu|eland|"
                               "dromedary|vicuna|guanaco|muntjac|peccary|musk ox|water buffalo|mouflon|takin|gaur|"
                               "zebu|nilgai|saiga|duiker|dik-dik|addax|hartebeest|topi|sitatunga|nyala|bushbuck|"
                               "gemsbok|pronghorn|caribou|chevrotain|babirusa|wapiti|buffalo|impala|springbok|bongo|"
                               "chamois|pig|hog"),
    "Cetacea": ("MAMMAL", "whale|dolphin|porpoise|narwhal|orca|humpback whale|sperm whale|blue whale|minke whale|"
                          "bowhead whale|grey whale|pilot whale|right whale|fin whale|sei whale|killer whale|"
                          "bottlenose dolphin|vaquita|rorqual|beluga|"
        "boto|baiji|tucuxi|susu"),
    "Perissodactyla": ("MAMMAL", "horse|zebra|rhinoceros|tapir|donkey|pony|onager|kiang|quagga|rhino|mule|"
        "brumby|kulan"),
    "Lagomorpha": ("MAMMAL", "rabbit|hare|pika|jackrabbit|cottontail"),
    "Chiroptera": ("MAMMAL", "fruit bat|vampire bat|pipistrelle|flying fox|bat|"
        "noctule|serotine|barbastelle|horseshoe bat|free-tailed bat"),
    "Eulipotyphla": ("MAMMAL", "hedgehog|shrew|desman|solenodon|moonrat|gymnure|mole"),
    "Diprotodontia": ("MAMMAL", "kangaroo|koala|wombat|wallaby|possum|quokka|wallaroo|cuscus|bettong|potoroo|pademelon|"
                                "sugar glider"),
    "Dasyuromorphia": ("MAMMAL", "quoll|numbat|dunnart|antechinus|Tasmanian devil|thylacine|kowari|planigale|"
        "mulgara|kaluta|ningaui"),
    "Didelphimorphia": ("MAMMAL", "opossum"),
    "Peramelemorphia": ("MAMMAL", "bandicoot|bilby"),
    "Afrosoricida": ("MAMMAL", "tenrec"),
    "Macroscelidea": ("MAMMAL", "sengi|elephant shrew"),
    "Pilosa": ("MAMMAL", "sloth|anteater|tamandua"),
    "Cingulata": ("MAMMAL", "armadillo|"
        "pichi"),
    "Proboscidea": ("MAMMAL", "elephant|mammoth|mastodon"),
    "Sirenia": ("MAMMAL", "manatee|dugong|sea cow"),
    "Pholidota": ("MAMMAL", "pangolin"),
    "Monotremata": ("MAMMAL", "platypus|echidna"),
    "Hyracoidea": ("MAMMAL", "hyrax|"
        "dassie"),
    "Tubulidentata": ("MAMMAL", "aardvark"),
    "Scandentia": ("MAMMAL", "treeshrew"),
    "Dermoptera": ("MAMMAL", "colugo"),
    # birds
    "Passeriformes": ("BIRD", "sparrow|finch|crow|raven|magpie|starling|wren|thrush|blackbird|warbler|canary|"
                              "nightingale|mockingbird|bluebird|chickadee|nuthatch|tanager|bunting|pipit|oriole|grackle|"
                              "goldfinch|bullfinch|chaffinch|greenfinch|siskin|linnet|redstart|wagtail|shrike|vireo|"
                              "kinglet|waxwing|treecreeper|bowerbird|lyrebird|honeyeater|sunbird|manakin|cotinga|"
                              "flycatcher|kingbird|meadowlark|bobolink|babbler|bulbul|myna|jackdaw|chough|"
                              "yellowhammer|whinchat|stonechat|wheatear|redwing|fieldfare|dunnock|firecrest|goldcrest|"
                              "blackcap|chiffchaff|whitethroat|bellbird|fairywren|pardalote|currawong|drongo|lark|jay|"
                              "robin|swallow|martin|cardinal|weaver|dipper|rook|nutcracker|phoebe|titmouse|cowbird|"
                              "catbird|tit"),
    "Accipitriformes": ("BIRD", "eagle|hawk|vulture|osprey|buzzard|goshawk|sparrowhawk|secretarybird|lammergeier|"
                                "bateleur|harrier|kite|griffon"),
    "Cathartiformes": ("BIRD", "condor"),
    "Falconiformes": ("BIRD", "falcon|kestrel|caracara|gyrfalcon|peregrine|merlin|hobby|"
        "lanner|saker|laggar|falconet"),
    "Strigiformes": ("BIRD", "owl|owlet|barn owl|snowy owl|tawny owl|screech owl|burrowing owl|eagle-owl"),
    "Anseriformes": ("BIRD", "goose|swan|mallard|eider|merganser|wigeon|pintail|gadwall|scaup|smew|bufflehead|"
                             "canvasback|shelduck|pochard|garganey|brant|screamer|duck|teal|shoveler|goldeneye"),
    "Galliformes": ("BIRD", "pheasant|partridge|peacock|ptarmigan|chicken|guineafowl|capercaillie|peafowl|francolin|"
                            "curassow|megapode|junglefowl|turkey|quail|grouse|"
        "tragopan|monal|chachalaca|guan|bobwhite|snowcock|koklass"),
    "Columbiformes": ("BIRD", "pigeon|dove|dodo|turtledove"),
    "Psittaciformes": ("BIRD", "parrot|macaw|cockatoo|parakeet|budgerigar|lorikeet|kea|kakapo|cockatiel|lovebird|lory|"
                               "kaka|rosella|galah|conure|budgie|amazon|"
        "caique|eclectus|kakariki|corella"),
    "Piciformes": ("BIRD", "woodpecker|toucan|barbet|sapsucker|honeyguide|jacamar|puffbird|wryneck|aracari|flicker|"
        "flameback|piculet"),
    "Charadriiformes": ("BIRD", "gull|tern|puffin|sandpiper|plover|avocet|auk|curlew|lapwing|oystercatcher|razorbill|"
                                "skua|guillemot|dunlin|seagull|kittiwake|turnstone|godwit|phalarope|jacana|dotterel|"
                                "sanderling|murre|sheathbill|pratincole|killdeer|snipe|stilt|knot|ruff|woodcock|"
                                "jaeger|noddy|"
        "redshank|greenshank|whimbrel|stint|tattler|willet|yellowlegs|dowitcher|courser|thick-knee|stone-curlew|skimmer|dovekie|murrelet|auklet"),
    "Pelecaniformes": ("BIRD", "pelican|heron|egret|ibis|spoonbill|bittern|hamerkop|shoebill"),
    "Ciconiiformes": ("BIRD", "stork|marabou|jabiru|openbill|adjutant"),
    "Gruiformes": ("BIRD", "coot|moorhen|limpkin|gallinule|takahe|crake|corncrake|weka|finfoot|crane|rail|trumpeter|"
        "sora|pukeko|swamphen"),
    "Otidiformes": ("BIRD", "bustard"),
    "Sphenisciformes": ("BIRD", "penguin|"
        "rockhopper|gentoo|chinstrap"),
    "Struthioniformes": ("BIRD", "ostrich"),
    "Casuariiformes": ("BIRD", "emu|cassowary"),
    "Rheiformes": ("BIRD", "rhea"),
    "Apterygiformes": ("BIRD", "kiwi"),
    "Tinamiformes": ("BIRD", "tinamou"),
    "Phoenicopteriformes": ("BIRD", "flamingo"),
    "Coraciiformes": ("BIRD", "kingfisher|bee-eater|motmot|kookaburra|tody|roller|"
        "dollarbird"),
    "Bucerotiformes": ("BIRD", "hornbill|hoopoe"),
    "Apodiformes": ("BIRD", "hummingbird|swiftlet|swift|"
        "treeswift"),
    "Cuculiformes": ("BIRD", "cuckoo|roadrunner|coucal|koel|ani|"
        "malkoha"),
    "Musophagiformes": ("BIRD", "turaco|"
        "go-away-bird|plantain-eater"),
    "Procellariiformes": ("BIRD", "albatross|petrel|shearwater|fulmar|prion|storm petrel|"
        "mollymawk"),
    "Suliformes": ("BIRD", "cormorant|gannet|frigatebird|anhinga|shag|darter|booby"),
    "Gaviiformes": ("BIRD", "loon|diver"),
    "Podicipediformes": ("BIRD", "grebe|dabchick"),
    "Caprimulgiformes": ("BIRD", "nightjar|whippoorwill|nighthawk|potoo|oilbird|frogmouth|"
        "poorwill|pauraque"),
    "Trogoniformes": ("BIRD", "trogon|quetzal"),
    "Coliiformes": ("BIRD", "mousebird"),
    "Cariamiformes": ("BIRD", "seriema"),
    "Opisthocomiformes": ("BIRD", "hoatzin"),
    # fish
    "Salmoniformes": ("FISH", "salmon|trout|grayling|whitefish|steelhead|sockeye|coho|taimen|huchen|inconnu|chinook|"
                              "char|"
        "kokanee|cisco|vendace|lenok"),
    "Cypriniformes": ("FISH", "carp|goldfish|minnow|loach|barbel|tench|rudd|koi|bream|dace|ide|gudgeon|danio|rasbora|"
                              "mahseer|zebrafish|roach|chub|bleak|barb|sucker|"
        "orfe|vimba|nase|shiner|bitterling"),
    "Siluriformes": ("FISH", "wels|pleco|corydoras|madtom|plecostomus|pangasius|catfish|bullhead|"
        "candiru|otocinclus|synodontis"),
    "Esociformes": ("FISH", "pickerel|muskellunge|mudminnow|pike"),
    "Gadiformes": ("FISH", "cod|haddock|hake|whiting|burbot|saithe|hoki|pollock|ling|grenadier|tusk|pout|"
        "cusk|tomcod|rattail"),
    "Clupeiformes": ("FISH", "herring|sardine|anchovy|shad|menhaden|sprat|pilchard|brisling|alewife|"
        "hilsa|anchoveta"),
    "Anguilliformes": ("FISH", "eel|moray|conger"),
    "Pleuronectiformes": ("FISH", "halibut|plaice|turbot|megrim|tonguefish|flounder|sole|brill|dab"),
    "Scombriformes": ("FISH", "tuna|mackerel|bonito|albacore|skipjack|escolar|butterfish|wahoo"),
    "Istiophoriformes": ("FISH", "marlin|sailfish|spearfish|swordfish"),
    "Tetraodontiformes": ("FISH", "pufferfish|triggerfish|filefish|boxfish|blowfish|mola|porcupinefish|cowfish"),
    "Lophiiformes": ("FISH", "anglerfish|monkfish|frogfish|batfish|goosefish|"
        "handfish|coffinfish"),
    "Syngnathiformes": ("FISH", "pipefish|trumpetfish|cornetfish|dragonet|seahorse|seadragon|goatfish"),
    "Scorpaeniformes": ("FISH", "scorpionfish|stonefish|sculpin|gurnard|lumpsucker|rockfish|greenling|sablefish|"
                                "lionfish|"
        "lingcod"),
    "Beloniformes": ("FISH", "needlefish|halfbeak|flyingfish|garfish|saury|ricefish"),
    "Acipenseriformes": ("FISH", "sturgeon|paddlefish|"
        "sterlet"),
    "Osteoglossiformes": ("FISH", "arapaima|arowana|knifefish|mooneye|elephantfish|"
        "goldeye"),
    "Characiformes": ("FISH", "piranha|pacu|hatchetfish|pencilfish|dourado|tetra|"
        "headstander|payara"),
    "Cyprinodontiformes": ("FISH", "guppy|swordtail|killifish|mosquitofish|platy|pupfish|mummichog|molly|"
        "topminnow|gambusia"),
    "Cichliformes": ("FISH", "cichlid|tilapia|discus|oscar|"
        "firemouth|severum"),
    "Perciformes": ("FISH", "walleye|zander|ruffe|grouper|weever|icefish|perch|snapper|bass|"
        "sauger|"
        "anthias|soapfish|toothfish|gunnel"),
    "Gobiiformes": ("FISH", "goby|mudskipper|"
        "dartfish"),
    "Blenniiformes": ("FISH", "blenny|"
        "triplefin"),
    "Labriformes": ("FISH", "wrasse|parrotfish|hogfish|"
        "tautog|cunner"),
    "Carangiformes": ("FISH", "pompano|amberjack|trevally|remora|cobia|mahi-mahi|barracuda|moonfish|scad|lookdown|"
                              "dolphinfish|roosterfish|jack|"
        "leerfish|queenfish"),
    "Centrarchiformes": ("FISH", "bluegill|crappie|pumpkinseed|"
        "warmouth"),
    "Anabantiformes": ("FISH", "gourami|betta|snakehead|"
        "paradisefish"),
    "Elopiformes": ("FISH", "tarpon|ladyfish"),
    "Albuliformes": ("FISH", "bonefish"),
    "Lamniformes": ("FISH", "mako|porbeagle|megamouth|basking shark|great white shark|goblin shark|thresher|"
                            "sand tiger"),
    "Carcharhiniformes": ("FISH", "blue shark|lemon shark|whitetip|blacktip|hammerhead|tiger shark|bull shark|catshark|"
                                  "houndshark|"
        "silky shark|dusky shark"),
    "Orectolobiformes": ("FISH", "nurse shark|wobbegong|carpet shark|whale shark|zebra shark|"
        "epaulette shark|bamboo shark"),
    "Myliobatiformes": ("FISH", "stingray|manta|eagle ray|"
        "devil ray|butterfly ray"),
    "Rhinopristiformes": ("FISH", "guitarfish|sawfish"),
    "Squaliformes": ("FISH", "dogfish|spurdog|gulper shark|lantern shark|sleeper shark"),
    "Coelacanthiformes": ("FISH", "coelacanth"),
    "Ceratodontiformes": ("FISH", "lungfish"),
    "Polypteriformes": ("FISH", "bichir|reedfish"),
    "Acanthuriformes": ("FISH", "surgeonfish|unicornfish|moorish idol|spadefish|croaker|weakfish"),
    "Spariformes": ("FISH", "porgy|scup|dentex|pinfish"),
    "Lampriformes": ("FISH", "opah|oarfish|ribbonfish|dealfish"),
    "Osmeriformes": ("FISH", "capelin|eulachon|ayu"),
    "Atheriniformes": ("FISH", "silverside|grunion|rainbowfish"),
    "Ophidiiformes": ("FISH", "pearlfish|brotula|cusk-eel"),
    "Hexanchiformes": ("FISH", "frilled shark|sixgill shark|sevengill shark"),
    "Stomiiformes": ("FISH", "dragonfish|bristlemouth|loosejaw"),
    "Aulopiformes": ("FISH", "lancetfish|barracudina|greeneye"),
    "Gasterosteiformes": ("FISH", "stickleback|tubesnout"),
    "Torpediniformes": ("FISH", "electric ray|torpedo ray"),
    "Gonorynchiformes": ("FISH", "milkfish"),
    "Amiiformes": ("FISH", "bowfin"),
    "Pteroclidiformes": ("BIRD", "sandgrouse"),
    "Eurypygiformes": ("BIRD", "kagu|sunbittern"),
    # reptiles
    "Squamata": ("REPTILE", "cobra|viper|mamba|rattlesnake|krait|taipan|copperhead|cottonmouth|kingsnake|milksnake|"
                            "garter snake|corn snake|hognose snake|fer-de-lance|boomslang|sea snake|coral snake|"
                            "tree snake|grass snake|whipsnake|massasauga|gaboon viper|puff adder|black mamba|king cobra|"
                            "blind snake|green mamba|iguana|gecko|chameleon|skink|anole|agama|komodo dragon|"
                            "gila monster|bearded dragon|frilled lizard|horned lizard|slowworm|glass lizard|tegu|"
                            "uromastyx|chuckwalla|monitor lizard|goanna|perentie|thorny devil|wall lizard|sand lizard|"
                            "sungazer|girdled lizard|night lizard|alligator lizard|collared lizard|racerunner|python|"
                            "anaconda|boa|adder|sidewinder|basilisk|monitor|rat snake|wolf snake|cat snake|bushmaster|"
                            "racer|whiptail|worm lizard|horned toad|"
        "mussurana|keelback|habu|lancehead|jararaca|vine snake|indigo snake|ribbon snake|pit viper|rinkhals|twig snake|brown snake|death adder|dugite|pine snake|ringneck snake|water snake|sand viper|horned viper|saw-scaled viper|bush viper|eyelash viper|tentacled snake|file snake|sunbeam snake|dice snake|smooth snake|ladder snake|cantil|urutu|terciopelo|kukri snake|flying snake|mud snake|rainbow snake|scarlet snake|glossy snake|lyre snake|night snake|lined snake|mangrove snake|spiny lizard|fence lizard|earless lizard|lava lizard|curly-tailed lizard|marine iguana|desert iguana|water dragon|shingleback|sleepy lizard|moloch|tokay|day gecko|galliwasp|beaded lizard|caiman lizard|ameiva|plated lizard|flat lizard|legless lizard|lizard|snake|"
        "bandy-bandy|jararacussu|surucucu"),
    "Testudines": ("REPTILE", "tortoise|turtle|terrapin|leatherback|hawksbill|snapping turtle|box turtle|"
                              "softshell turtle|sea turtle|mud turtle|musk turtle|map turtle|painted turtle|matamata|"
                              "loggerhead|slider|cooter|gopher tortoise|"
        "green turtle|olive ridley|flatback|pond turtle|wood turtle|spotted turtle|pancake tortoise|star tortoise|radiated tortoise|side-necked turtle|snake-necked turtle|Galapagos tortoise|Aldabra tortoise|diamondback terrapin|stinkpot|big-headed turtle|alligator snapping turtle|"
        "bog turtle|Blanding's turtle|hingeback tortoise|sulcata"),
    "Crocodilia": ("REPTILE", "crocodile|alligator|caiman|gharial|"
        "mugger|false gharial|dwarf crocodile|saltwater crocodile|"
        "black caiman|Nile crocodile|Chinese alligator|Cuban crocodile"),
    "Rhynchocephalia": ("REPTILE", "tuatara"),
}
ANIMALS = [(n, opt, order) for order, (opt, s) in ANIMAL_ORDERS.items() for n in _split(s)]

ANIMAL_NONCAT = {
    # mammals
    "seal": "a stamp; to close", "jaguar": "the car maker", "puma": "the sportswear brand", "cougar": "slang for a woman",
    "panther": "not one species; Black Panther, Pink Panther", "sable": "a colour and a fur", "mouse": "a computer mouse",
    "beaver": "vulgar slang", "buffalo": "the US city", "impala": "the car model", "springbok": "the rugby team",
    "bongo": "the drum", "chamois": "a cleaning cloth", "hog": "to hog",
    "mule": "a drug courier; a shoe", "bat": "a bat in sports", "mole": "a skin mark; a spy; the unit",
    "capuchin": "a friar; cappuccino", "beluga": "a sturgeon and its caviar (also a fish)", "flying fox": "a zip line",
    "sloth": "the sin", "mammoth": "an adjective, huge",
    # birds
    "lark": "a prank", "jay": "a given name; the letter", "robin": "a given name; Batman's partner",
    "swallow": "to swallow", "martin": "a given name", "cardinal": "the church office", "weaver": "a craft worker",
    "dipper": "a ladle; the Big Dipper", "rook": "the chess piece", "nutcracker": "the tool; the ballet",
    "phoebe": "a given name", "tit": "vulgar slang", "harrier": "a jet; a dog breed", "kite": "the toy",
    "griffon": "a dog breed; the griffin of myth", "merlin": "the wizard", "hobby": "a pastime", "duck": "to duck",
    "teal": "a colour", "shoveler": "one who shovels", "goldeneye": "the film", "turkey": "the country",
    "quail": "to quail", "grouse": "to complain", "amazon": "the river; the company", "flicker": "to flicker",
    "snipe": "to snipe", "stilt": "a pole", "knot": "a tie; the unit of speed", "ruff": "a collar",
    "woodcock": "vulgar slang", "jaeger": "a surname; a liqueur", "noddy": "a fool", "adjutant": "an officer",
    "crane": "the machine", "rail": "a railway bar", "trumpeter": "a musician", "roller": "a tool",
    "swift": "fast", "ani": "a given name", "shag": "vulgar slang; a carpet", "darter": "one who darts",
    "booby": "vulgar slang", "loon": "a crazy person", "diver": "a person who dives", "quetzal": "the currency",
    "bunting": "decorative flags", "kiwi": "the fruit; New Zealanders",

    # fish
    "char": "to burn", "chinook": "the helicopter", "roach": "a cockroach", "chub": "slang", "bleak": "bleak (adj.)",
    "barb": "a remark; a hook", "sucker": "a fool", "pike": "the weapon", "pollock": "Jackson Pollock",
    "ling": "a short name", "grenadier": "a soldier", "tusk": "a tooth", "pout": "to pout", "flounder": "to flounder",
    "sole": "a shoe sole; only", "brill": "slang for brilliant", "dab": "to dab", "wahoo": "an exclamation",
    "tetra": "a prefix; the packaging brand", "molly": "a given name; the drug", "discus": "the sport",
    "oscar": "the award", "perch": "to perch", "snapper": "a turtle; a photographer", "bass": "the instrument; a voice",
    "jack": "a given name; the tool", "thresher": "a farm machine", "hammerhead": "a hammer's head",
    # reptiles
    "python": "the programming language", "anaconda": "the software distribution", "boa": "a feather scarf",
    "adder": "a circuit; one who adds", "sidewinder": "the missile", "basilisk": "the creature of myth",
    "monitor": "a screen", "bushmaster": "the rifle", "racer": "one who races", "whiptail": "a whip's tail",
    "slider": "a control; a food", "cooter": "slang", "loggerhead": "at loggerheads",
}
ANIMAL_MISLEADING = {
    # names that embed, as a word, an animal of another option or an animal of no option (amphibian, invertebrate);
    # names whose embedded word is of the same option (sea lion, prairie dog, sparrowhawk) or no animal (komodo
    # dragon, gila monster) are kept
    "spider monkey": "spider", "turtledove": "turtle", "titmouse": "mouse", "cowbird": "cow", "catbird": "cat",
    "mousebird": "mouse", "frogmouth": "frog", "zebrafish": "zebra", "catfish": "cat", "bullhead": "bull",
    "porcupinefish": "porcupine", "cowfish": "cow", "frogfish": "frog", "batfish": "bat", "goosefish": "goose",
    "seahorse": "horse", "goatfish": "goat", "lionfish": "lion", "elephantfish": "elephant", "parrotfish": "parrot",
    "hogfish": "hog", "dolphinfish": "dolphin", "roosterfish": "rooster", "snakehead": "snake", "sand tiger": "tiger",
    "tiger shark": "tiger", "bull shark": "bull", "catshark": "cat", "houndshark": "hound", "whale shark": "whale",
    "zebra shark": "zebra", "eagle ray": "eagle", "dogfish": "dog", "spurdog": "dog", "rat snake": "rat",
    "wolf snake": "wolf", "cat snake": "cat", "worm lizard": "worm (an amphisbaenian, not a lizard)",
    "horned toad": "toad (an amphibian's name for a lizard)", "gopher tortoise": "gopher", "pumpkinseed": "a seed",
    "monitor lizard": "monitor (kept out with 'monitor')",
}
ANIMAL_TWO_OPTIONS = {}  # names listed under two options in ANIMAL_ORDERS are found and excluded by know4.py

# ---------------------------------------------------------------- elements: (name, symbol, option, periodic group)
_E = """hydrogen H NONMETAL 1|helium He NOBLE 18|lithium Li METAL 1|beryllium Be METAL 2|boron B METALLOID 13|
carbon C NONMETAL 14|nitrogen N NONMETAL 15|oxygen O NONMETAL 16|fluorine F NONMETAL 17|neon Ne NOBLE 18|
sodium Na METAL 1|magnesium Mg METAL 2|aluminium Al METAL 13|silicon Si METALLOID 14|phosphorus P NONMETAL 15|
sulfur S NONMETAL 16|chlorine Cl NONMETAL 17|argon Ar NOBLE 18|potassium K METAL 1|calcium Ca METAL 2|
scandium Sc METAL 3|titanium Ti METAL 4|vanadium V METAL 5|chromium Cr METAL 6|manganese Mn METAL 7|iron Fe METAL 8|
cobalt Co METAL 9|nickel Ni METAL 10|copper Cu METAL 11|zinc Zn METAL 12|gallium Ga METAL 13|germanium Ge METALLOID 14|
arsenic As METALLOID 15|selenium Se NONMETAL 16|bromine Br NONMETAL 17|krypton Kr NOBLE 18|rubidium Rb METAL 1|
strontium Sr METAL 2|yttrium Y METAL 3|zirconium Zr METAL 4|niobium Nb METAL 5|molybdenum Mo METAL 6|
technetium Tc METAL 7|ruthenium Ru METAL 8|rhodium Rh METAL 9|palladium Pd METAL 10|silver Ag METAL 11|
cadmium Cd METAL 12|indium In METAL 13|tin Sn METAL 14|antimony Sb METALLOID 15|tellurium Te METALLOID 16|
iodine I NONMETAL 17|xenon Xe NOBLE 18|caesium Cs METAL 1|barium Ba METAL 2|lanthanum La METAL Ln|cerium Ce METAL Ln|
praseodymium Pr METAL Ln|neodymium Nd METAL Ln|promethium Pm METAL Ln|samarium Sm METAL Ln|europium Eu METAL Ln|
gadolinium Gd METAL Ln|terbium Tb METAL Ln|dysprosium Dy METAL Ln|holmium Ho METAL Ln|erbium Er METAL Ln|
thulium Tm METAL Ln|ytterbium Yb METAL Ln|lutetium Lu METAL Ln|hafnium Hf METAL 4|tantalum Ta METAL 5|
tungsten W METAL 6|rhenium Re METAL 7|osmium Os METAL 8|iridium Ir METAL 9|platinum Pt METAL 10|gold Au METAL 11|
mercury Hg METAL 12|thallium Tl METAL 13|lead Pb METAL 14|bismuth Bi METAL 15|polonium Po METAL 16|
astatine At METALLOID 17|radon Rn NOBLE 18|francium Fr METAL 1|radium Ra METAL 2|actinium Ac METAL An|
thorium Th METAL An|protactinium Pa METAL An|uranium U METAL An|neptunium Np METAL An|plutonium Pu METAL An|
americium Am METAL An|curium Cm METAL An|berkelium Bk METAL An|californium Cf METAL An|einsteinium Es METAL An|
fermium Fm METAL An|mendelevium Md METAL An|nobelium No METAL An|lawrencium Lr METAL An|rutherfordium Rf METAL 4|
dubnium Db METAL 5|seaborgium Sg METAL 6|bohrium Bh METAL 7|hassium Hs METAL 8|meitnerium Mt METAL 9|
darmstadtium Ds METAL 10|roentgenium Rg METAL 11|copernicium Cn METAL 12|nihonium Nh METAL 13|flerovium Fl METAL 14|
moscovium Mc METAL 15|livermorium Lv METAL 16|tennessine Ts METALLOID 17|oganesson Og NOBLE 18"""
ELEMENT_OPTION_WORD = {"METAL": "METAL", "METALLOID": "METALLOID", "NONMETAL": "NONMETAL", "NOBLE": "NOBLE GAS"}
ELEMENTS = [(f.split()[0], f.split()[1], ELEMENT_OPTION_WORD[f.split()[2]], "group " + f.split()[3])
            for f in (x.strip() for x in _E.replace("\n", "").split("|")) if f]
ELEMENT_NONCAT = {
    "lead": "to lead", "iron": "the appliance; to iron", "tin": "a can", "gold": "a colour; a medal",
    "silver": "a colour; a medal", "copper": "a police officer (slang)", "mercury": "the planet; the god",
    "nickel": "the coin", "krypton": "Superman's planet", "cobalt": "a colour", "platinum": "a record award",
    "chromium": "the web browser", "neon": "lighting signs", "silicon": "Silicon Valley", "carbon": "a carbon copy",
}
ELEMENT_TWO_OPTIONS = {
    "polonium": "METAL or METALLOID", "astatine": "METALLOID, NONMETAL or METAL", "selenium": "NONMETAL or METALLOID",
    "tennessine": "predicted only", "oganesson": "predicted only (NOBLE GAS or not)", "nihonium": "predicted only",
    "flerovium": "predicted only", "moscovium": "predicted only", "livermorium": "predicted only",
    "copernicium": "predicted only", "hydrogen": "NONMETAL, also placed with group 1",
}

FACT_TYPES = {
    "country": dict(options=["AFRICA", "ASIA", "EUROPE", "AMERICA"], entities=COUNTRIES, noncat=COUNTRY_NONCAT,
                    misleading={}, two=COUNTRY_TWO_OPTIONS, cluster_kind="UN M49 subregion"),
    "animal": dict(options=["MAMMAL", "BIRD", "FISH", "REPTILE"], entities=ANIMALS, noncat=ANIMAL_NONCAT,
                   misleading=ANIMAL_MISLEADING, two=ANIMAL_TWO_OPTIONS, cluster_kind="taxonomic order"),
    "element": dict(options=["METAL", "METALLOID", "NONMETAL", "NOBLE GAS"], entities=ELEMENTS and
                    [(n, opt, grp) for n, _sym, opt, grp in ELEMENTS], noncat=ELEMENT_NONCAT, misleading={},
                    two=ELEMENT_TWO_OPTIONS, cluster_kind="periodic group"),
}
