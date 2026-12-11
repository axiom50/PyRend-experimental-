# PyForge

PyForge est un moteur de jeu Python léger proposant une API commune pour les jeux
2D et 3D. Il fournit une boucle à pas fixe, un ECS (entités et composants), un
graphe de scène parent/enfant avec transformations héritées, un bus d'événements,
des contrôles clavier/souris, de la
physique 2D AABB (gravité, forces, impulsions, restitution et déclencheurs) et
un rendu OpenGL 3.3 via ModernGL à la résolution de la fenêtre. Le rendu 3D
comprend projections perspective/orthographique, tampon de profondeur, matériaux
réglables (rugosité/métallicité), éclairage ambiant/directionnel et jusqu'à huit
lumières ponctuelles et huit projecteurs. Le rasteriseur logiciel reste disponible
via `pyforge.render`.

## Installation et lancement

```bash
python -m pip install -e .
python -m examples.demo
```

Pour ouvrir l'éditeur de scènes :

```bash
python -m pyforge.editor
```

Il propose un arbre de scène, un inspecteur, un navigateur de fichiers, des vues
2D/3D, l'ajout de sprites et de cubes, ainsi que l'exécution intégrée avec F6.
Ctrl+S sauvegarde le projet dans `project.scene.json`. Une scène sauvegardée peut
être ouverte avec `python -m pyforge.editor chemin/vers/scene.scene.json`.

Le projet nécessite Python 3.10 ou plus récent, pygame-ce, NumPy, psutil,
ModernGL et un pilote compatible OpenGL 3.3. L'éditeur s'ouvre par défaut en
plein écran à la résolution native détectée ; passer `resolution=(largeur,
hauteur)` à `SceneEditor` permet d'utiliser une fenêtre. La résolution des jeux
est contrôlée par `Engine(..., resolution=(largeur, hauteur))`. Le framerate
est illimité par défaut ; `target_fps=60` permet de le plafonner. Pour lancer
les tests :

```bash
python -m unittest discover -s tests -v
```

Le HUD de l'éditeur affiche les FPS, la RAM du processus et une estimation de la
VRAM utilisée par les textures et maillages gérés par PyForge.

## Exemple

```python
from pyforge import (
    Collider2D, Color, Engine, Entity, RigidBody2D, Scene, Sprite,
    Transform, Vector2, Vector3,
)

scene = Scene("main", background=Color(22, 27, 38))
player = Entity("player")
player.add(Transform(position=Vector3(0, 0, 0)))
player.add(Sprite(color=Color(80, 190, 255), size=(48, 48)))
player.add(Collider2D(Vector2(48, 48)))
player.add(RigidBody2D(mass=1.0))
scene.add(player)

engine = Engine(scene, title="Mon jeu", resolution=(960, 540))
engine.run()
```

Les scènes ont une gravité par défaut de `(0, -9.81)`. Les unités sont choisies
par le jeu. Les `RigidBody2D` intègrent leurs forces à chaque pas fixe et les
collisions AABB entre corps dynamiques et statiques sont résolues. Les callbacks
de composants incluent `on_collision`, `on_collision_stay`,
`on_collision_exit`, `on_trigger_enter` et `on_trigger_exit`.
Pour attacher un objet à un autre, appelez `parent.add_child(child)` ; les
transformations locales du fils sont alors composées avec celles de ses parents.

Pour la 3D, ajoutez un `Camera3D` à une entité et des `MeshRenderer` à vos objets.
`pyforge.primitives` fournit `cube()`, `plane()`, `sphere()` et `cylinder()`.
Configurez la caméra avec `Camera3D(projection="orthographic",
orthographic_size=12)` ou conservez la perspective (FOV 70° par défaut).
Ajoutez `AmbientLight`, `DirectionalLight`, `PointLight` ou `SpotLight` à une
entité transformée. Les maillages acceptent `MeshRenderer(mesh, roughness=0.3,
metallic=0.8)` pour régler leur réponse spéculaire.
Dans la vue 3D, `ZQSD` (ou `WASD`) déplace la caméra, `Maj` accélère, le clic
droit l'orbite, la molette zoome et `F` cadre l'objet sélectionné. Les coordonnées
2D et 3D sont exprimées en unités monde ; les angles sont en degrés.

## Architecture

- `pyforge.ecs` : cycle de vie des entités, composants et scènes.
- `pyforge.engine` : initialisation pygame/OpenGL, boucle à pas fixe et transitions.
- `pyforge.gpu` : rendu OpenGL 3.3, sprites 2D, maillages 3D et composition de l'interface.
- `pyforge.render` : renderer logiciel de secours, projection perspective et rasterisation NumPy.
- `pyforge.components` : transformations, caméras, matériaux, lumières, sprites, corps rigides et colliders.
- `pyforge.sceneio` : sauvegarde et chargement des scènes JSON.
- `pyforge.events` : abonnements synchrones avec désabonnement.

Le moteur garde une seule scène active. Les composants peuvent définir
`on_start()`, `update(dt)`, `fixed_update(dt)`, `on_collision(other)` et
`on_destroy()` selon leurs besoins.
