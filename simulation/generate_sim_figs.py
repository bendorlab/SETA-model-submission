#!/usr/bin/env python
# coding=utf-8

from pathlib import Path

import svgutils.transform as sg
from svgutils.compose import *


def make_label(letter, x_pos, y_pos):
    return Text(letter, x_pos, y_pos, size=10, weight='bold')

def make_figure_legend(x_pos, y_pos, title):
    return Text(title, x_pos, y_pos, size=8,  color="#333333", weight='bold')

no_scale = 1.25
BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "sim_figures"
COMPOSED_DIR = FIG_DIR / "composed"
twocolumn_width = 657
singlecolumn_width = 320


def svg(name, scale=no_scale):
    return SVG(str(FIG_DIR / name)).scale(scale)


### Fig2 ###

# fig2 = Figure(
#     "620",
#     "310",
#     Panel(
#         make_label("A", 0, 10),
#         svg("Fig2A-example-responses-stacked.svg").move(0, 10),
#         make_label("B", 420, 10),
#         svg("Fig2B-burst-threshold-map.svg").move(420, 10),
#     ).move(0, 0),
#     Panel(
#         make_label("C", 0, 0),
#         svg("Fig2C-omission-latency-l5-vs-chc.svg").move(0, 0),
#         make_label("D", 200, 0),
#         svg("Fig2D-omission-latency-l5-vs-echc.svg").move(200, 0),
#         make_label("E", 400, 0),
#         svg("Fig2E-omission-latency-chc-vs-echc.svg").move(400, 0),
#     ).move(0, 140),
#     make_figure_legend(0, 290, "Figure 2.")
# )
# fig2 = Figure(
#     twocolumn_width,
#     "220",
#     Panel(
#         make_label("A", 0, 10),
#         svg("Fig2B-burst-threshold-map.svg").move(0, 10),
#         make_label("B", 160, 10),
#         svg("Fig2C-omission-latency-l5-vs-chc.svg").move(160, 10),
#         make_label("C", 320, 10),
#         svg("Fig2D-omission-latency-l5-vs-echc.svg").move(320, 10),
#         make_label("D", 480, 10),
#         svg("Fig2E-omission-latency-chc-vs-echc.svg").move(480, 10),
#     ).move(0, 0),
#     make_figure_legend(0, 150, "Figure 2.")
# )
# fig2.save(str(COMPOSED_DIR / "Fig2.svg"))


### Fig3 ###

fig3 = Figure(
    twocolumn_width,
    "310",
    Panel(
        make_label("A", 0, 10),
        svg("Fig3A-sensory-examples.svg").move(0, 10),
        # make_label("B", 330, 10),
        # svg("Fig3B-late-sensory-delay-latency.svg").move(330, 10),
        # make_label("C", 490, 10),
        # svg("Fig3C-late-sensory-delay-map.svg").move(490, 10),
    ).move(0, 0),
    Panel(
        make_label("B", 0, 0),
        make_label("C", 160, 0),
        make_label("D", 320, 0),
        svg("Fig3B-sensory-drive-prediction-interaction.svg").move(0, 0),

        
        #make_label("D", 450, 0),
        #svg("Fig3C-late-sensory-delay-map.svg").move(450, 0),
    ).move(0, 160),
    make_figure_legend(0, 290, "Figure 2. Interaction between prediction and sensory input.")
)
fig3.save(str(COMPOSED_DIR / "Fig3.svg"))


### Fig4 ###

drawing_scale = 3.78
fig4 = Figure(
    "449",
    "420",
    Panel(
        make_label("A", 0, 10),
        svg("Fig4-vip.svg", scale=drawing_scale).move(100, 10),
    ).move(0, 0),
    Panel(
        make_label("B", 0, 10),
        svg("Fig4A-vip-examples.svg").move(0, 10),
    ).move(0, 80),
    Panel(
        make_label("C", 0, 0),
        make_label("D", 190, 0),
        #svg("Fig4C-vip-probabilities-and-omission-sweep.svg").move(0, 0),
        svg("Fig4D-vip-sensory-drive-interaction.svg").move(10, 0),
    ).move(0, 260),
    # Panel(
    #     make_label("D", 0, 0),
    #     svg("Fig4B-vip-interaction-maps.svg").move(0, 0),
    # ).move(0, 470),
    make_figure_legend(0, 400, "Figure 3. Scaling of the error magnitude by Vip interneurons."),
)
fig4.save(str(COMPOSED_DIR / "Fig4.svg"))


### Fig5 ###

# fig5 = Figure(
#     twocolumn_width,
#     "330",
#     Panel(
#         make_label("A", 0, 0),
#         svg("Fig2B-burst-threshold-map.svg").move(0, 0),
#         make_label("B", 170, 0),
#         make_label("C", 330, 0),
#         svg("Fig5-sensory-drive-prediction-interaction.svg").move(170, 0),
#     ).move(0, 10),
#     Panel(
#         make_label("D", 0, 0),
#         svg("Fig2C-omission-latency-l5-vs-chc.svg").move(0, 0),
#         make_label("E", 170, 0),
#         svg("Fig2D-omission-latency-l5-vs-echc.svg").move(175, 0),
#         # make_label("E", 320, 0),
#         # svg("Fig2E-omission-latency-chc-vs-echc.svg").move(320, 0),
#         make_label("F", 360, 0),
#         svg("Fig5-chc_vs_l4_map.svg").move(360, 0),
#     ).move(0, 160),
#     make_figure_legend(0, 320, "Figure 4. Temporal clamp failure reproduces positive psychotic symptoms."),
# )

fig5 = Figure(
    singlecolumn_width + 25,
    "450",
    Panel(
        make_label("A", 0, 0),
        svg("Fig2B-burst-threshold-map.svg").move(0, 10),
        make_label("B", 180, 0),
        svg("Fig5-chc_vs_l4_map.svg").move(180, 0),
    ).move(0, 10),
    Panel(
        make_label("C", 0, 0),
        make_label("D", 150, 0),
        svg("Fig5-sensory-drive-prediction-interaction.svg").move(0, 0),
    ).move(0, 150),
    Panel(
        make_label("E", 0, 0),
        svg("Fig2C-omission-latency-l5-vs-chc.svg").move(0, 0),
        make_label("F", 170, 0),
        svg("Fig2D-omission-latency-l5-vs-echc.svg").move(175, 0),
        # make_label("E", 320, 0),
        # svg("Fig2E-omission-latency-chc-vs-echc.svg").move(320, 0),
    ).move(0, 280),
    make_figure_legend(0, 430, "Figure 4. Temporal clamp failure reproduces positive psychotic symptoms."),
)
fig5.save(str(COMPOSED_DIR / "Fig5.svg"))
