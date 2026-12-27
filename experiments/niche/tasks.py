"""Niche tasks with answers by people. On Stack Exchange the people who ask and the editors choose the tags, which are the answers here.
WORK is for trying things out. KEPT is only for the final numbers.
name: (site, whole question or only its title, sentence for the app, {answer: tag})"""
WORK = {
    "minecraft": ("gaming", "title", "Sort Minecraft questions into commands, redstone, servers, mods and the launcher.",
                  {"commands": "minecraft-commands", "redstone": "minecraft-redstone", "servers": "minecraft-java-edition-server", "mods": "minecraft-mods", "launcher": "minecraft-launcher"}),
    "whichgame": ("gaming", "body", "Tell which video game a player's question is about: Minecraft, Skyrim, Pokemon Go, League of Legends, Diablo 3, Terraria or Civilization 5.",
                  {"Minecraft": "minecraft-java-edition", "Skyrim": "the-elder-scrolls-v-skyrim", "Pokemon Go": "pokemon-go", "League of Legends": "league-of-legends", "Diablo 3": "diablo-iii", "Terraria": "terraria", "Civilization 5": "civilization-v"}),
    "cooking": ("cooking", "title", "Sort cooking questions into baking, food safety, substitutions, equipment and flavor.",
                {"baking": "baking", "food safety": "food-safety", "substitutions": "substitutions", "equipment": "equipment", "flavor": "flavor"}),
    "chess": ("chess", "title", "Sort chess questions into openings, endgames, engines, rules, ratings and tournaments.",
              {"openings": "opening", "endgames": "endgame", "engines": "engines", "rules": "rules", "ratings": "rating", "tournaments": "tournament"}),
    "whichsport": ("sports", "title", "Tell which sport a question is about: soccer, cricket, baseball, American football, basketball, tennis or ice hockey.",
                   {"soccer": "football", "cricket": "cricket", "baseball": "baseball", "American football": "american-football", "basketball": "basketball", "tennis": "tennis", "ice hockey": "ice-hockey"}),
    "fitness": ("fitness", "body", "Sort fitness questions into running, weightlifting, weight loss, nutrition, injuries and stretching.",
                {"running": "running", "weightlifting": "weightlifting", "weight loss": "weight-loss", "nutrition": "nutrition", "injuries": "injury", "stretching": "stretching"}),
    "cricket": ("hf", "", "Tell from one line of live cricket commentary what happened on that ball: no run, run, four, six or wicket.", dict.fromkeys(["no run", "run", "four", "six", "wicket"])),
}
KEPT = {
    "dnd": ("rpg", "title", "Sort Dungeons & Dragons questions into spells, magic items, monsters, feats, character creation and running the game.",
            {"spells": "spells", "magic items": "magic-items", "monsters": "monsters", "feats": "feats", "character creation": "character-creation", "running the game": "gm-techniques"}),
    "bikes": ("bicycles", "body", "Sort bike repair questions into brakes, tires, chain, gears, wheels and frame.",
              {"brakes": "brakes", "tires": "tire", "chain": "chain", "gears": "derailleur", "wheels": "wheels", "frame": "frames"}),
    "brewing": ("homebrew", "title", "Tell whether a home brewing question is about beer, cider, wine or mead.",
                {"beer": "beer", "cider": "cider", "wine": "wine", "mead": "mead"}),
    "photo": ("photo", "title", "Sort photography questions into lenses, flash, exposure, editing, film and focus.",
              {"lenses": "lens", "flash": "flash", "exposure": "exposure", "editing": "post-processing", "film": "film", "focus": "autofocus"}),
    "garden": ("gardening", "body", "Sort gardening questions into lawn, watering, pruning, pests, soil and plant diseases.",
               {"lawn": "lawn", "watering": "watering", "pruning": "pruning", "pests": "pests", "soil": "soil", "plant diseases": "diseases"}),
    "outdoors": ("outdoors", "title", "Sort outdoor questions into hiking, climbing, camping, fishing, survival and boating.",
                 {"hiking": "hiking", "climbing": "rock-climbing", "camping": "camping", "fishing": "fishing", "survival": "survival", "boating": "boats"}),
    "steam": ("hf", "", "Tell whether a Steam review recommends the game.", dict.fromkeys(["yes", "no"])),
}
OWN = r"stack.?exchange|stack.?overflow|arqade|\bSE\b"        # the exam's own collection, which the search may not use
SAID = {n: t[2] for n, t in {**WORK, **KEPT}.items()}
