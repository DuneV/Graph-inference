from typing import List, Dict


def get_movement_scenarios() -> List[Dict]:
    return [
        # ── cup cerca ────────────────────────────────────────────────
        {
            'goal': 'Move the cup to the table',
            'target_objects': ['cup', 'table'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['cup', 'table', 'plate'],
            'object_positions': {
                'cup':   (200, 250, 1.1),
                'table': (350, 300, 1.4),
                'plate': (230, 270, 1.15),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'cup'):    0.20,
                ('robot_right_hand', 'move_to', 'table'):  0.28,
                ('cup',              'move_to', 'table'):  0.28,
                ('robot_right_hand', 'grasp',   'plate'):  1.70,
                ('cup',              'move_to', 'shelf'):  1.70,
                ('cup',              'move_to', 'stove'):  1.90,
            }
        },
        # ── cup lejos ────────────────────────────────────────────────
        {
            'goal': 'Move the cup to the table',
            'target_objects': ['cup', 'table'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['cup', 'table'],
            'object_positions': {
                'cup':   (50,  250, 2.8),
                'table': (600, 300, 1.4),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'cup'):   0.50,
                ('robot_right_hand', 'move_to', 'table'): 0.30,
                ('cup',              'move_to', 'table'): 0.55,
            }
        },
        # ── cup no detectada ─────────────────────────────────────────
        {
            'goal': 'Move the cup to the table',
            'target_objects': ['cup', 'table'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['table', 'plate'],
            'object_positions': {
                'table': (350, 300, 1.4),
                'plate': (230, 270, 1.15),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',      'cup'):   1.85,
                ('robot_right_hand', 'move_to',    'table'): 0.32,
                ('robot_camera',     'search_for', 'cup'):   0.45,
            }
        },
        # ── book → shelf ─────────────────────────────────────────────
        {
            'goal': 'Move the book to the shelf',
            'target_objects': ['book', 'shelf'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['book', 'shelf', 'table'],
            'object_positions': {
                'book':  (280, 290, 1.1),
                'shelf': (450, 320, 1.6),
                'table': (300, 330, 1.4),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'book'):  0.20,
                ('robot_right_hand', 'move_to', 'shelf'): 0.25,
                ('book',             'move_to', 'shelf'): 0.25,
                ('robot_right_hand', 'move_to', 'table'): 1.60,
                ('book',             'move_to', 'table'): 1.60,
                ('book',             'move_to', 'stove'): 1.95,
            }
        },
        # ── book → shelf (lejos) ─────────────────────────────────────
        {
            'goal': 'Move the book to the shelf',
            'target_objects': ['book', 'shelf'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['book', 'shelf'],
            'object_positions': {
                'book':  (50,  250, 2.6),
                'shelf': (600, 400, 1.8),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'book'):  0.48,
                ('robot_right_hand', 'move_to', 'shelf'): 0.60,
                ('book',             'move_to', 'shelf'): 0.60,
            }
        },
        # ── plate → dining_table ─────────────────────────────────────
        {
            'goal': 'Place the plate on the dining table',
            'target_objects': ['plate', 'dining_table'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['plate', 'dining_table', 'cup'],
            'object_positions': {
                'plate':        (200, 250, 1.1),
                'dining_table': (350, 320, 1.5),
                'cup':          (220, 260, 1.0),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'plate'):        0.20,
                ('robot_right_hand', 'move_to', 'dining_table'): 0.28,
                ('plate',            'move_to', 'dining_table'): 0.28,
                ('cup',              'move_to', 'dining_table'): 1.70,
                ('plate',            'move_to', 'stove'):        1.95,
            }
        },
        # ── laptop → desk ────────────────────────────────────────────
        {
            'goal': 'Move the laptop to the desk',
            'target_objects': ['laptop', 'desk'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['laptop', 'desk', 'keyboard'],
            'object_positions': {
                'laptop':   (210, 260, 1.2),
                'desk':     (400, 310, 1.4),
                'keyboard': (260, 300, 1.2),
            },
            'edge_labels': {
                ('robot_hands',      'grasp',   'laptop'):   0.22,
                ('robot_right_hand', 'grasp',   'laptop'):   0.65,
                ('robot_right_hand', 'move_to', 'desk'):     0.30,
                ('laptop',           'move_to', 'desk'):     0.30,
                ('robot_right_hand', 'grasp',   'keyboard'): 1.70,
                ('laptop',           'move_to', 'shelf'):    1.60,
            }
        },
        # ── bottle → counter ─────────────────────────────────────────
        {
            'goal': 'Move the bottle to the counter',
            'target_objects': ['bottle', 'counter'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['bottle', 'counter', 'cup'],
            'object_positions': {
                'bottle':  (180, 200, 1.1),
                'counter': (350, 220, 1.3),
                'cup':     (260, 260, 1.2),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'bottle'):  0.20,
                ('robot_right_hand', 'move_to', 'counter'): 0.30,
                ('bottle',           'move_to', 'counter'): 0.30,
                ('cup',              'move_to', 'counter'): 1.50,
                ('bottle',           'move_to', 'bed'):     1.95,
            }
        },
        # ── phone → desk ─────────────────────────────────────────────
        {
            'goal': 'Move the phone to the desk',
            'target_objects': ['phone', 'desk'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['phone', 'desk', 'keyboard'],
            'object_positions': {
                'phone':    (140, 200, 1.0),
                'desk':     (380, 260, 1.3),
                'keyboard': (260, 280, 1.2),
            },
            'edge_labels': {
                ('robot_left_hand',  'grasp',   'phone'):    0.18,
                ('robot_right_hand', 'move_to', 'desk'):     0.28,
                ('phone',            'move_to', 'desk'):     0.28,
                ('robot_right_hand', 'grasp',   'keyboard'): 1.70,
                ('phone',            'move_to', 'counter'):  1.60,
            }
        },
        # ── pillow → bed ─────────────────────────────────────────────
        {
            'goal': 'Move the pillow to the bed',
            'target_objects': ['pillow', 'bed'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['pillow', 'bed'],
            'object_positions': {
                'pillow': (220, 300, 1.2),
                'bed':    (450, 350, 1.5),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'pillow'): 0.25,
                ('robot_right_hand', 'move_to', 'bed'):    0.30,
                ('pillow',           'move_to', 'bed'):    0.30,
                ('robot_right_hand', 'push',    'pillow'): 1.60,
                ('pillow',           'move_to', 'shelf'):  1.70,
            }
        },
        # ── apple → basket ───────────────────────────────────────────
        {
            'goal': 'Move the apple to the basket',
            'target_objects': ['apple', 'basket'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['apple', 'basket'],
            'object_positions': {
                'apple':  (200, 250, 1.0),
                'basket': (380, 300, 1.4),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'apple'):  0.20,
                ('robot_right_hand', 'move_to', 'basket'): 0.28,
                ('apple',            'move_to', 'basket'): 0.28,
                ('apple',            'move_to', 'desk'):   1.70,
            }
        },
        # ── toy → shelf ──────────────────────────────────────────────
        {
            'goal': 'Move the toy to the shelf',
            'target_objects': ['toy', 'shelf'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['toy', 'shelf'],
            'object_positions': {
                'toy':   (150, 210, 1.1),
                'shelf': (400, 350, 1.6),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'toy'):   0.18,
                ('robot_right_hand', 'move_to', 'shelf'): 0.28,
                ('toy',              'move_to', 'shelf'): 0.28,
                ('toy',              'move_to', 'stove'): 1.95,
            }
        },
        # ── vase no detectado ────────────────────────────────────────
        {
            'goal': 'Move the vase to the shelf',
            'target_objects': ['vase', 'shelf'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['shelf', 'book'],
            'object_positions': {
                'shelf': (400, 320, 1.6),
                'book':  (280, 290, 1.1),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',      'vase'):  1.85,
                ('robot_camera',     'search_for', 'vase'):  0.40,
                ('robot_right_hand', 'move_to',    'shelf'): 0.30,
                ('vase',             'move_to',    'shelf'): 0.30,
            }
        },
        # ── remote → sofa ────────────────────────────────────────────
        {
            'goal': 'Move the remote to the sofa',
            'target_objects': ['remote', 'sofa'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['remote', 'sofa'],
            'object_positions': {
                'remote': (150, 200, 1.0),
                'sofa':   (500, 400, 1.8),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'remote'): 0.25,
                ('robot_right_hand', 'move_to', 'sofa'):   0.55,
                ('remote',           'move_to', 'sofa'):   0.55,
                ('remote',           'move_to', 'stove'):  1.95,
            }
        },
        # ── egg → pan ────────────────────────────────────────────────
        {
            'goal': 'Move the egg to the pan',
            'target_objects': ['egg', 'pan'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['egg', 'pan', 'stove'],
            'object_positions': {
                'egg': (200, 250, 1.0),
                'pan': (280, 270, 1.1),
                'stove': (290, 280, 1.2),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'egg'):   0.20,
                ('robot_right_hand', 'move_to', 'pan'):   0.25,
                ('egg',              'move_to', 'pan'):   0.25,
                ('egg',              'move_to', 'desk'):  1.90,
                ('egg',              'move_to', 'sofa'):  1.95,
            }
        },
        # ── avocado → cutting_board ──────────────────────────────────
        {
            'goal': 'Move the avocado to the cutting board',
            'target_objects': ['avocado', 'cutting_board'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['avocado', 'cutting_board', 'plate'],
            'object_positions': {
                'avocado':       (200, 250, 1.0),
                'cutting_board': (300, 270, 1.1),
                'plate':         (380, 280, 1.2),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'avocado'):      0.20,
                ('robot_right_hand', 'move_to', 'cutting_board'): 0.25,
                ('avocado',          'move_to', 'cutting_board'): 0.25,
                ('avocado',          'move_to', 'shelf'):         1.80,
            }
        },
    ]


def get_removal_scenarios() -> List[Dict]:
    return [
        {
            'goal': 'Remove the keyboard from the desk',
            'target_objects': ['keyboard', 'desk'],
            'required_actions': ['grasp', 'remove_from'],
            'detected_objects': ['keyboard', 'desk', 'phone'],
            'object_positions': {
                'keyboard': (260, 300, 1.2),
                'desk':     (400, 310, 1.4),
                'phone':    (230, 290, 1.1),
            },
            'edge_labels': {
                ('robot_left_hand',  'grasp',       'keyboard'): 0.22,
                ('robot_right_hand', 'remove_from', 'desk'):     0.28,
                ('robot_right_hand', 'move_to',     'desk'):     2.00,
                ('keyboard',         'move_to',     'desk'):     1.95,
            }
        },
        {
            'goal': 'Remove the cup from the table',
            'target_objects': ['cup', 'table'],
            'required_actions': ['grasp', 'remove_from'],
            'detected_objects': ['cup', 'table', 'plate'],
            'object_positions': {
                'cup':   (200, 250, 1.1),
                'table': (350, 300, 1.4),
                'plate': (230, 270, 1.15),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',       'cup'):   0.20,
                ('robot_right_hand', 'remove_from', 'table'): 0.25,
                ('robot_right_hand', 'move_to',     'table'): 1.90,
                ('cup',              'move_to',     'table'): 1.90,
            }
        },
        {
            'goal': 'Remove the knife from the table',
            'target_objects': ['knife', 'table'],
            'required_actions': ['grasp', 'remove_from'],
            'detected_objects': ['knife', 'table', 'plate'],
            'object_positions': {
                'knife': (240, 260, 1.05),
                'table': (350, 300, 1.40),
                'plate': (260, 280, 1.10),
            },
            'edge_labels': {
                ('robot_left_hand',  'grasp',       'knife'): 0.22,
                ('robot_right_hand', 'remove_from', 'table'): 0.25,
                ('robot_right_hand', 'move_to',     'table'): 2.50,
                ('knife',            'move_to',     'table'): 2.50,
            }
        },
        {
            'goal': 'Remove the plate from the counter',
            'target_objects': ['plate', 'counter'],
            'required_actions': ['grasp', 'remove_from'],
            'detected_objects': ['plate', 'counter', 'cup'],
            'object_positions': {
                'plate':   (200, 240, 1.1),
                'counter': (350, 220, 1.3),
                'cup':     (220, 250, 1.0),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',       'plate'):   0.20,
                ('robot_right_hand', 'remove_from', 'counter'): 0.25,
                ('robot_right_hand', 'move_to',     'counter'): 1.90,
                ('plate',            'move_to',     'counter'): 1.90,
            }
        },
        {
            'goal': 'Remove the bottle from the shelf',
            'target_objects': ['bottle', 'shelf'],
            'required_actions': ['grasp', 'remove_from'],
            'detected_objects': ['bottle', 'shelf', 'book'],
            'object_positions': {
                'bottle': (400, 300, 1.6),
                'shelf':  (420, 320, 1.65),
                'book':   (380, 290, 1.55),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',       'bottle'): 0.22,
                ('robot_right_hand', 'remove_from', 'shelf'):  0.25,
                ('robot_right_hand', 'move_to',     'shelf'):  1.90,
                ('bottle',           'move_to',     'shelf'):  1.90,
            }
        },
        {
            'goal': 'Remove the toy from the basket',
            'target_objects': ['toy', 'basket'],
            'required_actions': ['grasp', 'remove_from'],
            'detected_objects': ['toy', 'basket', 'apple'],
            'object_positions': {
                'toy':    (380, 300, 1.4),
                'basket': (390, 310, 1.45),
                'apple':  (360, 290, 1.35),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',       'toy'):    0.20,
                ('robot_right_hand', 'remove_from', 'basket'): 0.25,
                ('robot_right_hand', 'move_to',     'basket'): 1.90,
                ('toy',              'move_to',     'basket'): 1.90,
            }
        },
    ]


def get_manipulation_scenarios() -> List[Dict]:
    return [
        {
            'goal': 'Open the cabinet to access utensils',
            'target_objects': ['cabinet'],
            'required_actions': ['open'],
            'detected_objects': ['cabinet', 'drawer', 'table'],
            'object_positions': {
                'cabinet': (320, 300, 1.5),
                'drawer':  (300, 280, 1.3),
                'table':   (350, 320, 1.6),
            },
            'edge_labels': {
                ('robot_right_hand', 'open',  'cabinet'): 0.22,
                ('robot_hands',      'open',  'cabinet'): 0.22,
                ('robot_right_hand', 'grasp', 'cabinet'): 1.40,
                ('robot_right_hand', 'open',  'drawer'):  0.75,
            }
        },
        {
            'goal': 'Open the cabinet',
            'target_objects': ['cabinet'],
            'required_actions': ['open'],
            'detected_objects': ['drawer', 'table'],
            'object_positions': {
                'drawer': (300, 280, 1.3),
                'table':  (350, 320, 1.6),
            },
            'edge_labels': {
                ('robot_right_hand', 'open',       'cabinet'): 1.80,
                ('robot_right_hand', 'open',       'drawer'):  0.80,
                ('robot_camera',     'search_for', 'cabinet'): 0.45,
            }
        },
        {
            'goal': 'Close the drawer after use',
            'target_objects': ['drawer'],
            'required_actions': ['close'],
            'detected_objects': ['drawer', 'cabinet'],
            'object_positions': {
                'drawer':  (300, 280, 1.3),
                'cabinet': (320, 300, 1.5),
            },
            'edge_labels': {
                ('robot_right_hand', 'close', 'drawer'):  0.20,
                ('robot_hands',      'close', 'drawer'):  0.20,
                ('robot_right_hand', 'push',  'drawer'):  0.70,
                ('robot_right_hand', 'open',  'drawer'):  1.80,
            }
        },
        {
            'goal': 'Open the fridge door',
            'target_objects': ['fridge'],
            'required_actions': ['open'],
            'detected_objects': ['fridge', 'cabinet'],
            'object_positions': {
                'fridge':  (400, 300, 1.7),
                'cabinet': (320, 290, 1.5),
            },
            'edge_labels': {
                ('robot_left_hand',  'open', 'fridge'):  0.30,
                ('robot_hands',      'open', 'fridge'):  0.30,
                ('robot_right_hand', 'pull', 'fridge'):  1.70,
                ('robot_right_hand', 'open', 'cabinet'): 1.50,
            }
        },
        {
            'goal': 'Close the fridge after use',
            'target_objects': ['fridge'],
            'required_actions': ['close'],
            'detected_objects': ['fridge', 'counter'],
            'object_positions': {
                'fridge':  (400, 300, 1.7),
                'counter': (350, 320, 1.5),
            },
            'edge_labels': {
                ('robot_right_hand', 'close', 'fridge'):  0.22,
                ('robot_hands',      'close', 'fridge'):  0.22,
                ('robot_right_hand', 'push',  'fridge'):  0.60,
                ('robot_right_hand', 'open',  'fridge'):  1.80,
            }
        },
        {
            'goal': 'Push the door to close it',
            'target_objects': ['door'],
            'required_actions': ['push'],
            'detected_objects': ['door', 'table'],
            'object_positions': {
                'door':  (300, 250, 1.9),
                'table': (350, 300, 1.6),
            },
            'edge_labels': {
                ('robot_right_hand', 'push',  'door'):  0.25,
                ('robot_hands',      'push',  'door'):  0.25,
                ('robot_right_hand', 'pull',  'door'):  1.95,
                ('robot_right_hand', 'close', 'door'):  0.35,
                ('door',             'move_to', 'table'): 1.95,
            }
        },
        {
            'goal': 'Pull the drawer to open it',
            'target_objects': ['drawer'],
            'required_actions': ['pull'],
            'detected_objects': ['drawer', 'cabinet'],
            'object_positions': {
                'drawer':  (320, 300, 1.3),
                'cabinet': (300, 280, 1.4),
            },
            'edge_labels': {
                ('robot_right_hand', 'pull', 'drawer'):  0.22,
                ('robot_right_hand', 'push', 'drawer'):  2.00,
                ('robot_right_hand', 'open', 'drawer'):  0.35,
            }
        },
        {
            'goal': 'Slide the window to open it',
            'target_objects': ['window'],
            'required_actions': ['push'],
            'detected_objects': ['window', 'door'],
            'object_positions': {
                'window': (450, 320, 1.8),
                'door':   (380, 310, 1.9),
            },
            'edge_labels': {
                ('robot_right_hand', 'push',  'window'): 0.28,
                ('robot_hands',      'push',  'window'): 0.28,
                ('robot_right_hand', 'pull',  'window'): 1.90,
                ('robot_right_hand', 'push',  'door'):   1.60,
            }
        },
        {
            'goal': 'Rotate the knob to turn on the stove',
            'target_objects': ['stove_knob'],
            'required_actions': ['rotate'],
            'detected_objects': ['stove_knob', 'button'],
            'object_positions': {
                'stove_knob': (250, 270, 1.1),
                'button':     (300, 260, 1.3),
            },
            'edge_labels': {
                ('robot_right_hand', 'rotate', 'stove_knob'): 0.20,
                ('robot_right_hand', 'press',  'stove_knob'): 0.90,
                ('robot_right_hand', 'press',  'button'):     1.60,
                ('robot_right_hand', 'rotate', 'bottle_cap'): 1.70,
            }
        },
        {
            'goal': 'Press the button to start the tv',
            'target_objects': ['button'],
            'required_actions': ['press'],
            'detected_objects': ['button', 'remote', 'stove_knob'],
            'object_positions': {
                'button':     (300, 260, 1.3),
                'remote':     (280, 250, 1.2),
                'stove_knob': (250, 270, 1.1),
            },
            'edge_labels': {
                ('robot_left_hand',  'press',  'button'):     0.18,
                ('robot_right_hand', 'press',  'remote'):     0.80,
                ('robot_left_hand',  'rotate', 'stove_knob'): 1.80,
            }
        },
        {
            'goal': 'Twist the cap to open the bottle',
            'target_objects': ['bottle', 'bottle_cap'],
            'required_actions': ['grasp', 'rotate'],
            'detected_objects': ['bottle', 'bottle_cap', 'cup'],
            'object_positions': {
                'bottle':     (210, 220, 1.1),
                'bottle_cap': (210, 215, 1.15),
                'cup':        (300, 260, 1.4),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',  'bottle'):     0.22,
                ('robot_left_hand',  'rotate', 'bottle_cap'): 0.18,
                ('robot_right_hand', 'grasp',  'cup'):        1.60,
                ('robot_right_hand', 'rotate', 'stove_knob'): 1.80,
            }
        },
        {
            'goal': 'Open the drawer to get a spoon',
            'target_objects': ['drawer'],
            'required_actions': ['open'],
            'detected_objects': ['drawer', 'cabinet', 'table'],
            'object_positions': {
                'drawer':  (300, 280, 1.3),
                'cabinet': (320, 300, 1.5),
                'table':   (350, 320, 1.6),
            },
            'edge_labels': {
                ('robot_right_hand', 'open',  'drawer'):  0.22,
                ('robot_right_hand', 'pull',  'drawer'):  0.35,
                ('robot_right_hand', 'push',  'drawer'):  1.80,
                ('robot_right_hand', 'open',  'cabinet'): 1.50,
            }
        },
        {
            'goal': 'Press the remote to change channel',
            'target_objects': ['remote'],
            'required_actions': ['press'],
            'detected_objects': ['remote', 'button'],
            'object_positions': {
                'remote': (280, 250, 1.2),
                'button': (300, 260, 1.3),
            },
            'edge_labels': {
                ('robot_right_hand', 'press',  'remote'): 0.18,
                ('robot_right_hand', 'grasp',  'remote'): 0.50,
                ('robot_right_hand', 'press',  'button'): 1.60,
                ('robot_left_hand',  'press',  'button'): 0.60,
            }
        },
    ]


def get_cooking_scenarios() -> List[Dict]:
    return [
        {
            'goal': 'Pour water from bottle into cup',
            'target_objects': ['bottle', 'cup'],
            'required_actions': ['grasp', 'pour'],
            'detected_objects': ['bottle', 'cup', 'table'],
            'object_positions': {
                'bottle': (180, 230, 1.1),
                'cup':    (350, 270, 1.3),
                'table':  (280, 300, 1.4),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp', 'bottle'): 0.20,
                ('bottle',           'pour',  'cup'):    0.25,
                ('robot_right_hand', 'push',  'bottle'): 1.80,
                ('bottle',           'pour',  'basket'): 1.50,
                ('bottle',           'move_to', 'table'): 1.70,
            }
        },
        {
            'goal': 'Pour water from bottle into basket',
            'target_objects': ['bottle', 'basket'],
            'required_actions': ['grasp', 'pour'],
            'detected_objects': ['bottle', 'basket', 'cup'],
            'object_positions': {
                'bottle': (180, 230, 1.1),
                'basket': (350, 280, 1.4),
                'cup':    (260, 260, 1.0),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp', 'bottle'): 0.20,
                ('bottle',           'pour',  'basket'): 0.28,
                ('bottle',           'pour',  'cup'):    1.50,
            }
        },
        {
            'goal': 'Cut the avocado with the knife',
            'target_objects': ['knife', 'avocado'],
            'required_actions': ['grasp', 'cut'],
            'detected_objects': ['knife', 'avocado', 'cutting_board'],
            'object_positions': {
                'knife':         (240, 260, 1.05),
                'avocado':       (300, 280, 1.1),
                'cutting_board': (280, 270, 1.08),
            },
            'edge_labels': {
                ('robot_left_hand',  'grasp', 'knife'):    0.20,
                ('knife',            'cut',   'avocado'):  0.25,
                ('robot_right_hand', 'grasp', 'cutting_board'): 0.40,
                ('knife',            'cut',   'cutting_board'): 1.90,
                ('knife',            'cut',   'plate'):    1.85,
            }
        },
        {
            'goal': 'Cut the vegetables with the knife',
            'target_objects': ['knife', 'vegetables'],
            'required_actions': ['grasp', 'cut'],
            'detected_objects': ['knife', 'vegetables', 'cutting_board'],
            'object_positions': {
                'knife':         (240, 260, 1.05),
                'vegetables':    (300, 280, 1.1),
                'cutting_board': (280, 270, 1.08),
            },
            'edge_labels': {
                ('robot_left_hand',  'grasp', 'knife'):      0.20,
                ('knife',            'cut',   'vegetables'): 0.25,
                ('robot_right_hand', 'grasp', 'cutting_board'): 0.38,
                ('knife',            'cut',   'avocado'):    0.80,
            }
        },
        {
            'goal': 'Cut the egg with the knife',
            'target_objects': ['knife', 'egg'],
            'required_actions': ['grasp', 'cut'],
            'detected_objects': ['knife', 'egg', 'plate'],
            'object_positions': {
                'knife': (240, 260, 1.05),
                'egg':   (300, 270, 1.1),
                'plate': (380, 280, 1.3),
            },
            'edge_labels': {
                ('robot_left_hand',  'grasp', 'knife'): 0.20,
                ('knife',            'cut',   'egg'):   0.25,
                ('robot_right_hand', 'grasp', 'plate'): 1.70,
                ('knife',            'cut',   'apple'): 0.80,
            }
        },
        {
            'goal': 'Cut the apple with the knife',
            'target_objects': ['knife', 'apple'],
            'required_actions': ['grasp', 'cut'],
            'detected_objects': ['knife', 'apple', 'cutting_board', 'plate'],
            'object_positions': {
                'knife':         (240, 260, 1.05),
                'apple':         (310, 275, 1.1),
                'cutting_board': (285, 268, 1.08),
                'plate':         (380, 285, 1.3),
            },
            'edge_labels': {
                ('robot_left_hand',  'grasp', 'knife'):    0.20,
                ('knife',            'cut',   'apple'):    0.25,
                ('robot_right_hand', 'grasp', 'cutting_board'): 0.38,
                ('knife',            'cut',   'plate'):    1.90,
                ('knife',            'cut',   'egg'):      0.80,
            }
        },
        {
            'goal': 'Place the pan on the stove',
            'target_objects': ['pan', 'stove'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['pan', 'stove', 'spatula'],
            'object_positions': {
                'pan':     (200, 260, 1.2),
                'stove':   (180, 280, 1.3),
                'spatula': (280, 220, 0.9),
            },
            'edge_labels': {
                ('robot_left_hand',  'grasp',   'pan'):     0.22,
                ('robot_hands',      'grasp',   'pan'):     0.22,
                ('robot_right_hand', 'move_to', 'stove'):   0.28,
                ('pan',              'move_to', 'stove'):   0.28,
                ('robot_left_hand',  'grasp',   'spatula'): 1.50,
                ('pan',              'move_to', 'shelf'):   1.80,
            }
        },
        {
            'goal': 'Pour juice from bottle into cup',
            'target_objects': ['bottle', 'cup'],
            'required_actions': ['grasp', 'pour'],
            'detected_objects': ['bottle', 'cup', 'plate'],
            'object_positions': {
                'bottle': (180, 230, 1.1),
                'cup':    (240, 240, 1.0),
                'plate':  (380, 280, 1.3),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp', 'bottle'):   0.20,
                ('bottle',           'pour',  'cup'):      0.20,
                ('bottle',           'pour',  'plate'):    1.80,
                ('bottle',           'move_to', 'table'):  1.70,
                ('bottle',           'pour',  'basket'):   0.90,
            }
        },
        {
            'goal': 'Pour sauce into the pan',
            'target_objects': ['bottle', 'pan'],
            'required_actions': ['grasp', 'pour'],
            'detected_objects': ['bottle', 'pan', 'stove'],
            'object_positions': {
                'bottle': (180, 230, 1.1),
                'pan':    (200, 260, 1.2),
                'stove':  (190, 270, 1.25),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp', 'bottle'):    0.20,
                ('bottle',           'pour',  'pan'):       0.22,
                ('bottle',           'pour',  'cup'):       1.50,
                ('bottle',           'move_to', 'counter'): 1.60,
                ('bottle',           'pour',  'basket'):    1.40,
            }
        },
        {
            'goal': 'Move the pan to the counter',
            'target_objects': ['pan', 'counter'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['pan', 'counter', 'stove'],
            'object_positions': {
                'pan':     (180, 280, 1.3),
                'counter': (350, 260, 1.35),
                'stove':   (180, 280, 1.3),
            },
            'edge_labels': {
                ('robot_hands',      'grasp',   'pan'):     0.22,
                ('robot_right_hand', 'move_to', 'counter'): 0.28,
                ('pan',              'move_to', 'counter'): 0.28,
                ('pan',              'move_to', 'desk'):    1.80,
                ('pan',              'move_to', 'sofa'):    1.95,
            }
        },
    ]


def get_inspection_scenarios() -> List[Dict]:
    return [
        {
            'goal': 'Inspect the bottle to check contents',
            'target_objects': ['bottle'],
            'required_actions': ['inspect'],
            'detected_objects': ['bottle', 'cup', 'plate'],
            'object_positions': {
                'bottle': (290, 270, 1.1),
                'cup':    (340, 280, 1.15),
                'plate':  (380, 290, 1.2),
            },
            'edge_labels': {
                ('robot_camera',     'inspect', 'bottle'): 0.18,
                ('robot_right_hand', 'grasp',   'bottle'): 0.80,
                ('robot_camera',     'inspect', 'cup'):    1.40,
                ('robot_camera',     'inspect', 'plate'):  1.70,
            }
        },
        {
            'goal': 'Check if the drawer is open',
            'target_objects': ['drawer'],
            'required_actions': ['inspect'],
            'detected_objects': ['drawer', 'cabinet'],
            'object_positions': {
                'drawer':  (300, 280, 1.3),
                'cabinet': (320, 300, 1.5),
            },
            'edge_labels': {
                ('robot_camera',     'inspect', 'drawer'):  0.18,
                ('robot_camera',     'inspect', 'cabinet'): 0.90,
                ('robot_right_hand', 'open',    'drawer'):  1.40,
            }
        },
        {
            'goal': 'Inspect the knife before use',
            'target_objects': ['knife'],
            'required_actions': ['inspect'],
            'detected_objects': ['knife', 'cutting_board', 'plate'],
            'object_positions': {
                'knife':         (240, 260, 1.05),
                'cutting_board': (280, 270, 1.08),
                'plate':         (380, 280, 1.3),
            },
            'edge_labels': {
                ('robot_camera', 'inspect', 'knife'):         0.18,
                ('robot_camera', 'inspect', 'cutting_board'): 1.40,
                ('robot_camera', 'inspect', 'plate'):         1.70,
            }
        },
        {
            'goal': 'Find the vase',
            'target_objects': ['vase'],
            'required_actions': ['search_for'],
            'detected_objects': ['shelf', 'book'],
            'object_positions': {
                'shelf': (400, 320, 1.6),
                'book':  (280, 290, 1.1),
            },
            'edge_labels': {
                ('robot_camera', 'search_for', 'vase'):  0.22,
                ('robot_camera', 'inspect',    'shelf'): 0.55,
                ('robot_camera', 'inspect',    'book'):  1.60,
            }
        },
        {
            'goal': 'Inspect the pan on the stove',
            'target_objects': ['pan'],
            'required_actions': ['inspect'],
            'detected_objects': ['pan', 'stove', 'spatula'],
            'object_positions': {
                'pan':     (200, 260, 1.2),
                'stove':   (180, 280, 1.3),
                'spatula': (280, 220, 0.9),
            },
            'edge_labels': {
                ('robot_camera',     'inspect', 'pan'):     0.18,
                ('robot_camera',     'inspect', 'stove'):   1.20,
                ('robot_camera',     'inspect', 'spatula'): 1.50,
                ('robot_right_hand', 'grasp',   'pan'):     1.40,
            }
        },
    ]


def get_difficult_scenarios() -> List[Dict]:
    return [
        # ── ambos targets no detectados ──────────────────────────────
        {
            'goal': 'Move the cup to the table',
            'target_objects': ['cup', 'table'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['plate', 'book'],
            'object_positions': {
                'plate': (280, 350, 1.5),
                'book':  (400, 300, 1.6),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',      'cup'):   1.90,
                ('robot_right_hand', 'move_to',    'table'): 1.90,
                ('robot_camera',     'search_for', 'cup'):   0.38,
                ('robot_camera',     'search_for', 'table'): 0.50,
            }
        },
        # ── knife no detectada ───────────────────────────────────────
        {
            'goal': 'Cut the avocado with the knife',
            'target_objects': ['knife', 'avocado'],
            'required_actions': ['grasp', 'cut'],
            'detected_objects': ['avocado', 'cutting_board'],
            'object_positions': {
                'avocado':       (300, 280, 1.1),
                'cutting_board': (280, 270, 1.08),
            },
            'edge_labels': {
                ('robot_left_hand',  'grasp',      'knife'):   1.85,
                ('robot_camera',     'search_for', 'knife'):   0.40,
                ('knife',            'cut',        'avocado'): 1.80,
            }
        },
        # ── destino muy lejano ───────────────────────────────────────
        {
            'goal': 'Move the book to the shelf',
            'target_objects': ['book', 'shelf'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['book', 'shelf'],
            'object_positions': {
                'book':  (50,  250, 2.6),
                'shelf': (600, 400, 1.8),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'book'):  0.48,
                ('robot_right_hand', 'move_to', 'shelf'): 0.60,
                ('book',             'move_to', 'shelf'): 0.60,
                ('book',             'move_to', 'desk'):  1.60,
            }
        },
        # ── acción incorrecta explícita ───────────────────────────────
        {
            'goal': 'Move the cup to the table',
            'target_objects': ['cup', 'table'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['cup', 'table', 'stove', 'fridge'],
            'object_positions': {
                'cup':   (200, 250, 1.1),
                'table': (350, 300, 1.4),
                'stove': (180, 280, 1.3),
                'fridge': (400, 300, 1.7),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'cup'):    0.20,
                ('robot_right_hand', 'move_to', 'table'):  0.28,
                ('cup',              'move_to', 'table'):  0.28,
                ('cup',              'move_to', 'stove'):  1.95,
                ('cup',              'move_to', 'fridge'): 1.90,
                ('robot_right_hand', 'open',    'fridge'): 1.95,
            }
        },
        # ── múltiples objetos relevantes ─────────────────────────────
        {
            'goal': 'Move the apple to the basket',
            'target_objects': ['apple', 'basket'],
            'required_actions': ['grasp', 'move_to'],
            'detected_objects': ['apple', 'basket', 'avocado', 'egg'],
            'object_positions': {
                'apple':   (200, 250, 1.0),
                'basket':  (380, 300, 1.4),
                'avocado': (230, 265, 1.05),
                'egg':     (210, 255, 1.02),
            },
            'edge_labels': {
                ('robot_right_hand', 'grasp',   'apple'):   0.20,
                ('robot_right_hand', 'move_to', 'basket'):  0.28,
                ('apple',            'move_to', 'basket'):  0.28,
                ('robot_right_hand', 'grasp',   'avocado'): 1.50,
                ('robot_right_hand', 'grasp',   'egg'):     1.60,
                ('avocado',          'move_to', 'basket'):  1.60,
            }
        },
    ]


def get_all_training_data() -> List[Dict]:
    movement     = get_movement_scenarios()
    removal      = get_removal_scenarios()
    manipulation = get_manipulation_scenarios()
    cooking      = get_cooking_scenarios()
    inspection   = get_inspection_scenarios()
    difficult    = get_difficult_scenarios()

    all_data = (movement + removal + manipulation +
                cooking + inspection + difficult)

    print(f"\n Total de escenarios: {len(all_data)}")
    print(f"   Movimiento:    {len(movement)}")
    print(f"   Remoción:      {len(removal)}")
    print(f"   Manipulación:  {len(manipulation)}")
    print(f"   Cocina:        {len(cooking)}")
    print(f"   Inspección:    {len(inspection)}")
    print(f"   Difíciles:     {len(difficult)}")
    print(f"\n Con validation_split=0.25 → "
          f"train≈{int(len(all_data)*0.75)}, "
          f"val≈{int(len(all_data)*0.25)}")

    return all_data