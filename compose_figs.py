#!/usr/bin/env python
#coding=utf-8

import svgutils.transform as sg
from svgutils.compose import *
import sys

def make_label(let, x_pos, y_pos, fontsize=12):
    return Text(let, x_pos, y_pos, size=fontsize, weight='bold')

def make_figure_legend(x_pos, y_pos, title):
    return Text(title, x_pos, y_pos, size=10,  color="#333333", weight='bold')

#my_scale = 3.0
my_scale = 3.78
no_scale = 1.25

### Fig1 ###
twocolumn_width = 657

fig1 = Figure(twocolumn_width, "480",
    Panel(
        make_label("A", 0, 10),
        SVG("Figures/Fig1-mouse-screen.svg").scale(3.0).move(15,10),
        SVG("Figures/Fig1-stimulus_fig.svg").scale(my_scale).move(170,10)
        ),
    Panel(
        make_label("B", 0, 0),
        SVG("Figures/Fig1-repetition-raster.svg"
           ).scale(no_scale).move(0,0),
        SVG("Figures/Fig1-repetition-isi-bursting.svg"
           ).scale(no_scale).move(380,0),
        # make_label("C", 530, 0),
        # SVG("Figures/Fig1-example-l5-unit-fsb.svg"
        #    ).scale(no_scale).move(530,0),
    ).move(0, 110),
    Panel(
        make_label("C", 0, 0),
        SVG("Figures/Fig1-repetition-stat.svg").scale(no_scale).move(0,5),
        make_label("D", 310, 0),
        SVG("Figures/Fig1-repetition-fr.svg").scale(no_scale).move(310,0)
        #make_label("E", 360, 0),
        #SVG("Figures/Fig1-repetition-fsb-model.svg").move(360,5),
        #SVG("Figures/Fig2-fsb-spont-omission-boxplot.svg").move(360, 5)
    ).move(0, 240),
    make_figure_legend(0, 400, "Figure 5. L5 bursting scales with positive and negative prediction errors.")
)
fig1.save("figures/composed/Fig1.svg")


# Supplementary panels
figs1 = Figure(twocolumn_width, "700",
    Panel(
        make_label("A", 0, 10),
        SVG("Figures/FigS1-stimulus_fig.svg"
           ).scale(my_scale).move(0,10),
    ).move(0, 0),
    Panel(
        make_label("B", 0, 20),
        SVG("Figures/Fig1-pre-post-raster.svg"
           ).scale(no_scale).move(0,20),
        SVG("Figures/Fig1-pre-post-isi-bursting.svg"
           ).scale(no_scale).move(310,20),
        make_label("C", 480, 0),
        SVG("Figures/Fig1-fsb-pre-post-hist.svg"
            ).scale(no_scale).move(480,0),
    ).move(0,70),
    
    Panel(
        make_label("D", 0, 0),
        SVG("Figures/FigS1-novel-raster.svg"
            ).scale(no_scale).move(0,20),
        make_label("E", 310, 0),
        SVG("Figures/Fig4-fsb-early-late-rep1-hist.svg"
           ).scale(no_scale).move(310,0),
        make_label("F", 480, 0),
        SVG("Figures/Fig4-fr-early-late-rep1-hist.svg"
           ).scale(no_scale).move(480,0),
    ).move(0,220),
    # Panel(
    #     make_label("S1D", 0, 0),
    #     SVG("Figures/Fig1-fsb-pre-post-pct.svg"
    #        ).scale(no_scale).move(0,5),
    # ).move(0,700),
    
    #Grid(20,20)
    make_figure_legend(0, 390, "Figure S1. L5 bursting scales proportionally to positive prediction error magnitude. Related to Figure 5.")
)
figs1.save("figures/composed/FigS1.svg")


### Fig2 ###

fig2 = Figure(twocolumn_width, "510",
    Panel(
        make_label("A", 0, 10),
        SVG("Figures/Fig2-spont-omission-raster.svg"
           ).scale(no_scale).move(0,15),
        # SVG("Figures/Fig2-spont-omission-isi-bursting.svg"
        #    ).scale(no_scale).move(360,15),
    ).move(0,0),
    Panel(
        make_label("B", 0, 0),
        SVG("Figures/Fig2-fr-spont-omission-hist.svg"
           ).scale(no_scale).move(0,5),
    ).move(0,140),
    Panel(
        make_label("C", 0, 0),
        SVG("Figures/Fig2-fsb-spont-omission-boxplot.svg").move(0,5),
        make_label("D", 180, 0),
        SVG("Figures/Fig2-fsb-spont-omission-hist.svg"
           ).scale(no_scale).move(180,5),
    ).move(0,320),
    #Grid(20,20)
    make_figure_legend(0, 500, "Figure 6. L5 bursting decreases with negative error.")
)
fig2.save("figures/composed/Fig2.svg")

### Fig3 ###

fig3 = Figure(twocolumn_width, "500",
    Panel(
        make_label("A", 0, 10),
        SVG("Figures/noise_corrs_rep1.svg"
           ).scale(no_scale).move(0,15),
        Text("Repetition 1", 235, 10, size=10, font="Arial", color="#333333"),
    ).move(0,0),
    Panel(
        make_label("B", 0, 0),
        SVG("Figures/noise_corrs_postomission.svg"
           ).scale(no_scale).move(0, 5),
        Text("Postomission", 235, 10, size=10, font="Arial", color="#333333"),
    ).move(0,180),
    make_figure_legend(0, 360, "Figure S2. L5 bursts are decoupled from L2/3 spiking. Related to Figure 5.")
    #Grid(20,20)
)
fig3.save("figures/composed/Fig3.svg")



### Fig4 ###

fig4 = Figure("750", "600",
    Panel(
        make_label("A", 0, 10),
        SVG("Figures/Fig4-fsb-running-stationary-rep1-hist.svg"
           ).scale(no_scale).move(0,15),
        make_label("B", 350, 10),
        SVG("Figures/Fig4-fr-running-stationary-rep1-hist.svg"
           ).scale(no_scale).move(350,15),
    ).move(0,0),
    Panel(
        make_label("C", 0, 0),
        SVG("Figures/Fig4-fsb-running-stationary-omission-hist.svg"
           ).scale(no_scale).move(0,0),
        make_label("D", 350, 0),
        SVG("Figures/Fig4-fr-running-stationary-omission-hist.svg"
           ).scale(no_scale).move(350,0),
    ).move(0,190),
    # Panel(
    #     make_label("E", 0, 0),
    #     SVG("Figures/Fig4-fsb-running-stationary-spont-hist.svg"
    #        ).scale(no_scale).move(0,0),
    #     make_label("F", 350, 0),
    #     SVG("Figures/Fig4-fr-running-stationary-spont-hist.svg"
    #        ).scale(no_scale).move(350,0),
    # ).move(0,380),
    make_figure_legend(0, 380, "Figure 7. Locomotion scales positive but not negative error."),
    #Grid(20,20)
)

fig4.save("figures/composed/Fig4.svg")