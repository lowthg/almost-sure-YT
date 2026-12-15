import numpy as np
from manim import *
import sys
from manim import ManimColor

sys.path.append('../../')
import manimhelper as mh
from common.wigner import *

col_txt = ManimColor( r'#FFAC2B')
col_pi = col_special * 0.5 + ORANGE * 0.5
col_int = col_op
col_a = col_num
col_irr = YELLOW

def rate_func_log(x):
    """
    x1 * exp(at), x1 * exp(a) = x2
    """
    a = np.log(x)
    b = x - 1
    return lambda t: (np.exp(a*t) - 1) / b

class Irrationality(Scene):
    bgcolor = GREY
    trcolor = BLACK

    def __init__(self):
        config.background_color = self.trcolor if config.transparent else self.bgcolor
        super().__init__()

    def get_series(self):
        eq1 = MathTex(r'\sum_{n=1}^\infty', r'\frac{1}{n^3\sin^2n}')
        VGroup(eq1[0][1], eq1[1][1]).set_color(col_op)
        VGroup(eq1[1][-5:-2]).set_color(col_trig)
        VGroup(eq1[0][2], eq1[1][-1], eq1[1][-7]).set_color(col_x)
        VGroup(eq1[0][-1], eq1[1][0], eq1[1][3], eq1[1][-2]).set_color(col_num)
        VGroup(eq1[0][0]).set_color(col_special)
        VGroup(eq1[0][3]).set_color(WHITE*0.85)
        return eq1

    def construct(self):
        self.do_anim()

    def do_anim(self, just_eq=False):
        MathTex.set_default(font_size=80, stroke_width=1.5)
        eq1 = self.get_series().set_z_index(2)
        eq3 = MathTex(r'\frac{1}{n^3\sin^2 n}', r'>', r'1').set_z_index(2)

        eq4 = MathTex(r'\frac1{n^3\lvert n-m\pi\rvert^2}', r'\gtrsim', r'1').set_z_index(2)
        eq5 = MathTex(r'\lvert n-m\pi \rvert', r'\lesssim', r'\frac{1}{n^{\frac32}}').set_z_index(2)
        eq6 = MathTex(r'\left\lvert\frac nm-\pi\right\rvert', r'\lesssim', r'\frac{1}{mn^{\frac32}}').set_z_index(2)
        eq6 = VGroup(eq6[0][:3], eq6[0][3:-3], eq6[0][-3:], eq6[1], eq6[2])
        eq7 = MathTex(r'\left\lvert\frac nm-\pi\right\rvert', r'\lesssim', r'c', r'\frac{1}{m^{\frac52}}').set_z_index(2)
        eq7 = VGroup(eq7[0][:3], eq7[0][3:-3], eq7[0][-3:], eq7[1], eq7[2], eq7[3])
        eq8 = MathTex(r'\left\lvert x-\frac pq\right\rvert', r'<', r'c', r'\frac{1}{q^{\frac52}}').set_z_index(2)
        eq8 = VGroup(eq8[0][:4], eq8[0][4:-4], eq8[0][-4:], eq8[1], eq8[2], eq8[3])
        eq9 = MathTex(r'\left\lvert x-\frac pq\right\rvert', r'<', r'c', r'\frac{1}{q^r}').set_z_index(2)
        eq9 = VGroup(eq9[0][:4], eq9[0][4:-4], eq9[0][-4:], eq9[1], eq9[2], eq9[3])
        eq10 = MathTex(r'0', r'<', r'\left\lvert x-\frac pq\right\rvert', r'<', r'c', r'\frac{1}{q^r}').set_z_index(2)
        eq10 = VGroup(eq10[0], eq10[1], eq10[2][:4], eq10[2][4:-4], eq10[2][-4:], eq10[3], eq10[4], eq10[5])

        mh.rtransform.copy_colors = True
        mh.stretch_replace.copy_colors=True
        VGroup(eq3[2], eq10[0]).set_color(col_num)
        VGroup(eq4[0][4], eq4[0][9], eq5[2][-2], eq5[2][1], eq6[1][1], eq6[0], eq6[2],
               eq8[0], eq8[2]).set_color(col_op)
        VGroup(eq4[0][7], eq8[1][2::2], eq8[5][2]).set_color(col_x)
        VGroup(eq4[0][8]).set_color(col_pi)
        VGroup(eq8[1][0]).set_color(col_p)
        VGroup(eq9[-1][-1]).set_color(col_irr)

        eq1.to_edge(DOWN, buff=0.6)
        eq2 = eq1[1].copy().move_to(ORIGIN, coor_mask=RIGHT)
        mh.align_sub(eq3, eq3[0], eq2, coor_mask=UP)
        mh.align_sub(eq4, eq4[2], eq3[2], coor_mask=UP)
        mh.align_sub(eq5, eq5[1], eq4[1], coor_mask=UP)
        mh.align_sub(eq6, eq6[3], eq5[1], coor_mask=UP)
        mh.align_sub(eq7, eq7[3], eq6[3], coor_mask=UP)
        mh.align_sub(eq8, eq8[3], eq7[3], coor_mask=UP)
        mh.align_sub(eq9, eq9[3], eq8[3])
        mh.align_sub(eq10, eq10[5], eq9[3], coor_mask=UP)

        if just_eq:
            VGroup(eq10[2], eq10[3][3], eq10[4], eq10[7][1]).set_color(col_op)
            VGroup(eq10[3][-1], eq10[3][2], eq10[7][2]).set_color(col_x)
            VGroup(eq10[3][0]).set_color(col_p)
            eq10[7][0].set_color(col_num)
            eq10[6].set_color(col_var)
            eq10[7][-1].set_color(col_irr)
            return(eq10)

        box = SurroundingRectangle(VGroup(eq1, eq2, eq4), stroke_width=0, stroke_opacity=0, fill_opacity=0.6, fill_color=BLACK,
                                   buff=0.2, corner_radius=0.15)
        box2 = SurroundingRectangle(VGroup(eq10), stroke_width=0, stroke_opacity=0, fill_opacity=0.6, fill_color=BLACK,
                                    buff=0.2, corner_radius=0.15)

        # start scene with eq1 and box, then transform to eq2, then to eq3, then to eq4, then eq5
        self.add(eq1, box)
        self.play(FadeOut(eq1[0]), mh.rtransform(eq1[1], eq2))
        self.wait(0.1)
        self.play(mh.rtransform(eq2, eq3[0], run_time=1.4),
                  Succession(Wait(0.4), FadeIn(eq3[1:])))
        self.wait(0.1)
        shift = mh.diff(eq3[1], eq4[1]) + UP*0.18
        self.play(FadeOut(eq3[0][4:7]), AnimationGroup(
            mh.rtransform(eq3[0][:4], eq4[0][:4], eq3[2], eq4[2], eq3[0][7], eq4[0][-1],
                          eq3[0][-1], eq4[0][5]),
            FadeOut(eq3[1], shift=shift), FadeIn(eq4[1], shift=shift),
            run_time=1.6
        ),
                  Succession(Wait(0.8), FadeIn(eq4[0][4], eq4[0][6:10])))

        self.wait(0.1)
        eq4_1 = MathTex(r'>').move_to(eq4[1]).align_to(eq4[1], UP)
        eq5_1 = MathTex(r'<').move_to(eq5[1]).align_to(eq5[1], UP)
        eq4_2 = MathTex(r'\sim').move_to(eq4[1]).align_to(eq4[1], DOWN)
        eq5_2 = MathTex(r'\sim').move_to(eq5[1]).align_to(eq5[1], DOWN)
        self.remove(eq4[1])
        self.play(AnimationGroup(
            mh.rtransform(eq4[0][4:-1], eq5[0][:], eq4[2][0], eq5[2][0],
                          eq4[0][-1], eq5[2][-1]),
            mh.rtransform(eq4[0][2], eq5[2][2], path_arc=60*DEGREES),
            mh.stretch_replace(eq4[0][3], eq5[2][3], path_arc=60*DEGREES),
            eq4_2.animate.move_to(eq5_2),
            # ReplacementTransform(eq4[1], eq5[1]),
            eq4_1.animate.stretch(-1, 0, about_point=(eq4_1.get_center()+eq5_1.get_center())/2),
            run_time=1.6
        ), FadeOut(eq4[0][:2]),
        Succession(Wait(0.6), FadeIn(eq5[2][1])),
        Succession(Wait(0.8), FadeIn(eq5[2][-2])))
        self.remove(eq4_1, eq4_2)
        self.add(eq5[1])
        self.wait(0.1)

        self.play(AnimationGroup(
            mh.rtransform(eq5[0][1], eq6[1][0], eq5[0][2], eq6[1][3], eq5[0][4], eq6[1][4],
                          eq5[0][3], eq6[1][2],
                          eq5[1], eq6[3], eq5[2][:2], eq6[4][:2], eq5[2][2:], eq6[4][3:]),
            mh.rtransform(eq5[0][3].copy(), eq6[4][2], path_arc=50*DEGREES),
            mh.stretch_replace(eq5[0][0], eq6[0], eq5[0][-1], eq6[2], copy_colors=False),
            run_time=1.5
        ),
        Succession(Wait(0.8), FadeIn(eq6[1][1])))

        # substitute n approx pi * m into eq6
        eq7_1 = MathTex(r'n', r'\approx', r'm\pi', font_size=70)
        VGroup(eq7_1[0], eq7_1[2][0]).set_color(col_x)
        eq7_1[2][1].set_color(col_pi)
        eq7_1.next_to(eq6, RIGHT, buff=0.6)
        eq7_1 = mh.eq_shadow(eq7_1)
        self.wait(0.1)
        self.play(FadeIn(eq7_1))
        self.wait(0.1)

        eq7_2 = mh.eq_shadow(eq7, bg_stroke_width=0)
        self.play(AnimationGroup(mh.rtransform(eq6[:4], eq7[:4], eq6[4][:2], eq7[5][:2],
                                eq6[4][2], eq7[5][2], eq6[4][5:], eq7[5][4:]),
                                mh.rtransform(eq7_1[2][0], eq7_2[5][2], path_arc=-60*DEGREES),
                  FadeOut(eq6[4][3], target_position=eq7[5][2]),
                  mh.stretch_replace(eq6[4][4], eq7[5][3]),
                                 run_time=1.4),
                    Succession(Wait(0.4), FadeIn(eq7[4].set_color(col_var))),
                  FadeOut(eq7_1[:2], eq7_1[2][1]))
        self.remove(eq7_2[5][2])

        self.wait(0.1)
        circ = mh.circle_eq(eq7[1][-1], scale=0.6).set_z_index(10)
        self.play(Create(circ, rate_func=linear, run_time=0.6))
        self.wait(0.1)
        eq8_1 = eq8[1][0].copy().move_to(eq7[1][-1], coor_mask=RIGHT)
        self.play(mh.fade_replace(eq7[1][-1], eq8_1))
        self.wait(0.1)
        self.play(FadeOut(circ))

        self.wait(0.1)
        eq7_3 = MathTex(r'<').move_to(eq7[3]).align_to(eq7[3], UP)
        eq7_4 = MathTex(r'\sim').move_to(eq7[3]).align_to(eq7[3], DOWN)
        self.remove(eq7[3])
        self.play(mh.rtransform(eq7[1][1], eq8[1][3], eq7[1][3], eq8[1][1], eq7[4:5], eq8[4:5],
                                eq7[5][:2], eq8[5][:2], eq7[5][-3:], eq8[5][-3:],
                                eq7_3, eq8[3], eq8_1, eq8[1][0]),
                  mh.fade_replace(eq7[1][0], eq8[1][2]),
                  mh.fade_replace(eq7[1][2], eq8[1][4]),
                  mh.fade_replace(eq7[5][2], eq8[5][2]),
                  FadeOut(eq7_4),
                  mh.stretch_replace(eq7[0], eq8[0], eq7[2], eq8[2], copy_colors=False))

        circ = mh.circle_eq(eq8[5][2:], scale=0.6).set_z_index(10)
        self.wait(0.1)
        self.play(Create(circ, rate_func=linear, run_time=0.6))
        self.play(mh.rtransform(eq8[:5], eq9[:5], eq8[5][:3], eq9[5][:3]),
                  FadeOut(eq8[5][-3:]),
                  FadeIn(eq9[5][-1]))
        self.wait(0.1)
        self.play(FadeOut(circ))
        self.wait(0.1)
        self.play(mh.rtransform(eq9[:], eq10[2:], box, box2, run_time=1.5),
                  Succession(Wait(0.7), FadeIn(eq10[:2])))

        self.wait()

def get_numberline(xmax=6.3, step=10):
    ax1 = NumberLine(x_range=(0,xmax, step), stroke_width=8, length=10, include_ticks=True, include_tip=True,
                     tip_width=DEFAULT_ARROW_TIP_LENGTH*1.4, tip_height=DEFAULT_ARROW_TIP_LENGTH*1.4).set_z_index(.1)
    ax1.get_tip().set_stroke(width=0)
    ax1.ticks.set_z_index(4)
    mh.rtransform.copy_colors = False
    ax1.get_tip().set_stroke(width=0)

    eqr = MathTex(r'r', color=col_irr, font_size=60, stroke_width=1.5).set_z_index(.1)
    eqr.next_to(ax1.get_right(), RIGHT, buff=0.5)
    eq0 = MathTex(r'0', font_size=50, stroke_width=1, color=col_num).next_to(ax1.n2p(0), DOWN, buff=0.4).set_z_index(.1)

    return ax1, eqr, eq0

def get_split_numberline(ax1, x=1., shadow=True, left=0., down=0.4, up=0.4, mu_opacity=1):
    p1 = ax1.n2p(x)
    p_right = ax1.get_tip().get_left()
    line1 = Line(p1 + UP * up, p1 + DOWN * down, stroke_width=8, color=YELLOW).set_z_index(30)
    eqmu1 = MathTex(r'\mu', font_size=70, color=col_irr).next_to(line1, UP, buff=0.2)[0][0].set_z_index(4)
    eqmu1.set_opacity(mu_opacity)
    if shadow:
        eqmu1 = VGroup(eqmu1, eqmu1.copy().set_stroke(width=14, color=BLACK).set_z_index(3))
    p1[0] = min(p1[0], p_right[0])
    line_left = Line(ax1.n2p(left), p1, stroke_width=8, color=RED).set_z_index(2)
    line_right = Line(p1, p_right, stroke_width=8, color=GREEN).set_z_index(2)
    return VGroup(eqmu1, line1, line_left, line_right)


class IrrationalityMeasure(Irrationality):
    bgcolor = BLACK
    def construct(self):
        self.do_anim()

    def do_anim(self, just_eq=False):
        eq1 = Irrationality.do_anim(self, just_eq=True)
        eq2 = MathTex(r'\left\lvert\sin p\right\rvert', r'\lesssim', r'c', r'\frac{1}{q^{r-1}}', font_size=80)
        eq2 = VGroup(eq2[0][:1], eq2[0][1:-1], eq2[0][-1:], *eq2[1:])
        eq3 = MathTex(r'\frac1{\sin^2 n}', r'\gtrsim', r'c_2', r'n^{2r-2}', font_size=80)
        eq4 = MathTex(r'\frac1{n^3\sin^2 n}', r'\gtrsim', r'c_2', r'n^{2r-5}', font_size=80)
        eq2[:4:2].set_color(col_op)
        eq2[-1][-1].set_color(col_num)
        eq4[0][2].set_color(col_x)
        eq4[0][3].set_color(col_num)
        eq3[0][0].set_color(col_num)
        eq3[0][1].set_color(col_op)
        mh.align_sub(eq2, eq2[-1][1], eq1[-1][1], coor_mask=UP).shift(RIGHT*0.6)
        mh.align_sub(eq3, eq3[1], eq2[3])
        mh.align_sub(eq4, eq4[1], eq3[1])
        eqa2 = MathTex(r'n^{-a}', font_size=80)[0][1:]
        eqa2[1].set_color(col_irr)
        eqa2.move_to(eq4[-1][-4:])
        circ2 = mh.circle_eq(eq4[-1][-4:], scale=0.6).set_z_index(10)

        if just_eq:
            eq4[-1][-4:].set_opacity(0)
            VGroup(eq4[0][0], eq4[0][-2]).set_color(col_num)
            eq4[0][-5:-2].set_color(col_trig)
            eq4[0][1].set_color(col_op)
            eq4[2].set_color(col_var)
            VGroup(eq4[0][-1], eq4[3][0]).set_color(col_x)
            return eq4, eqa2, circ2

        xmax = 6.3
        low_op=0.2

        ax1, eqr, eq0 = get_numberline(xmax)
        VGroup(ax1, eqr, eq0).shift(UP)

        p1 = ax1.n2p(2.5)
        parr1 = p1
        dir1 = UP * 1.8 + LEFT * 1.5
        parr2 = ax1.n2p(1.3)
        dir2 = p1 + dir1 - parr2
        parr3 = ax1.n2p(4.5)
        dir3 = dir1 + LEFT*0.5
        dir6 = (dir3 + parr3 - p1)*0.9
        arr1 = Arrow(parr1 + dir1 * (1-0.2/np.linalg.norm(dir1)), parr1, stroke_width=8, color=YELLOW, buff=0.1,
                     max_stroke_width_to_length_ratio=40, max_tip_length_to_length_ratio=0.4).set_z_index(30)
        eqr1 = MathTex(r'r', font_size=50, stroke_width=1.5, color=col_irr).move_to(parr1 + dir1)
        arr2 = Arrow(parr2 + dir2 * (1-0.2/np.linalg.norm(dir2)), parr2, stroke_width=8, color=RED, buff=0.1,
                     max_stroke_width_to_length_ratio=40, max_tip_length_to_length_ratio=0.4).set_z_index(30)
        arr3 = Arrow(parr2, eq1[2].get_top() + UL*0.1, stroke_width=8, color=RED, buff=0.1,
                     max_stroke_width_to_length_ratio=40, max_tip_length_to_length_ratio=0.4).set_z_index(30)
        arr4 = Arrow(parr3 + dir3 * (1-0.2/np.linalg.norm(dir3)), parr3, stroke_width=8, color=GREEN, buff=0.1,
                     max_stroke_width_to_length_ratio=40, max_tip_length_to_length_ratio=0.4).set_z_index(30)
        eqr4 = MathTex(r'r', font_size=50, stroke_width=1.5, color=col_irr).move_to(parr3 + dir3)
        arr5 = Arrow(parr3, eq1[4].get_top() + UR*0.2, stroke_width=8, color=GREEN, buff=0.1,
                     max_stroke_width_to_length_ratio=40, max_tip_length_to_length_ratio=0.4).set_z_index(30)
        arr6 = Arrow(p1 + dir6 * (1-0.2/np.linalg.norm(dir6)), p1, stroke_width=8, color=YELLOW, buff=0.1,
                     max_stroke_width_to_length_ratio=40, max_tip_length_to_length_ratio=0.4).set_z_index(30)
        eqr6 = MathTex(r'r', font_size=50, stroke_width=1.5, color=col_irr).move_to(p1 + dir6)
        arr7 = Arrow(p1 + dir6 * (1-0.3/np.linalg.norm(dir6)), p1, stroke_width=8, color=YELLOW, buff=0.1,
                     max_stroke_width_to_length_ratio=40, max_tip_length_to_length_ratio=0.4).set_z_index(30)

        split1 = get_split_numberline(ax1, 2.5)
        txt_left = Tex(r'\sf infinitely many', font_size=55, color=col_txt)
        txt_left.next_to(arr3.get_center(), LEFT, buff=0).set_z_index(2).shift(DOWN*0.4)

        txt_right = Tex(r'\sf finitely many', font_size=55, color=col_txt)
        txt_right.next_to(arr5.get_center(), RIGHT, buff=0).set_z_index(2).shift(RIGHT*0.4)

        txt1 = Tex(r'\sf irrationality measure (', r'$\mu$', r')', font_size=55, color=col_txt)
        txt1[1].set_color(col_irr)
        txt1.move_to(p1+dir6)

        eq_left = MathTex(r'r', r'<', r'\mu', font_size=60)
        eq_right = MathTex(r'r', r'>', r'\mu', font_size=60)
        VGroup(eq_left[::2], eq_right[::2]).set_color(col_irr)
        eq_left.move_to(txt_left.get_center()).shift(UP*0.3)
        eq_right.move_to(txt_right.get_center()).shift(UP*0.2)
        txt_left2 = txt_left.copy().next_to(eq_left, DOWN, buff=0.2, coor_mask=UP)
        txt_right2 = txt_right.copy().next_to(eq_right, DOWN, buff=0.2, coor_mask=UP)

        self.add(eq1, ax1, eqr, eq0)
        self.play(FadeIn(split1[1], arr1, eqr1))
        self.wait(0.1)
        self.play(FadeIn(split1[2], rate_func=linear),
                  mh.rtransform(arr1, arr2),)
        self.wait(0.1)
        self.play(FadeIn(arr3, txt_left))
        self.wait(0.1)
        self.play(mh.rtransform(eqr1, eqr4, arr2, arr4, run_time=1.4),
                  Succession(Wait(0.4), FadeIn(split1[3], rate_func=linear)))
        self.wait(0.1)
        self.play(FadeIn(arr5, txt_right))
        self.wait(0.1)
        self.play(mh.rtransform(arr4, arr6, eqr4, eqr6, run_time=1.3))
        self.wait(0.1)
        self.play(FadeOut(eqr6), FadeIn(txt1), mh.rtransform(arr6, arr7))
        self.wait(0.1)
        self.play(Succession(Wait(0.9), FadeIn(eq_left[:2], eq_right[:2])),
                  mh.rtransform(txt1[1][0].copy(), eq_left[2][0],
                                txt1[1][0].copy(), eq_right[2][0],
                                txt_left, txt_left2,
                                txt_right, txt_right2,
                                run_time=1.7))

        eqpi = MathTex(r'\pi', font_size=80, color=col_pi).set_z_index(2)
        eqpi.move_to(eq1[3][0]).align_to(eq1[3][0], DOWN)
        circ = mh.circle_eq(eq1[3][0], scale=0.6).set_z_index(10)
        self.wait(0.1)
        self.play(Create(circ, rate_func=linear, run_time=0.6))
        self.wait(0.1)
        self.play(FadeOut(eq1[3][0]), FadeIn(eqpi))

        # flint hills compare vs 5/2
        p2 = ax1.n2p(5)
        split2 = get_split_numberline(ax1, 5)
        p3 = ax1.n2p(3)
        line3 = Line(p3+UP*0.4, p3+DOWN*0.4, stroke_width=8, color=col_num).set_z_index(29)

        eqfrac1 = MathTex(r'5/2', font_size=70, color=col_num).set_z_index(2).next_to(line3, UP, buff=0.2)
        eqfrac1[0][1].set_color(col_op)
        self.wait(0.1)
        self.play(FadeOut(arr7, txt1[::2], circ),
                  mh.rtransform(split1[1:], split2[1:],
                                txt1[1][0], split2[0][0],
                                run_time=1.5),
                  Succession(Wait(0.7), FadeIn(line3, eqfrac1)))

        gp_right = VGroup(eq_right, txt_right2, arr5)
        self.play(gp_right.animate.set_opacity(low_op))


        shift=eq2[3].get_top() - eq1[5].get_top()
        eq2_1 = MathTex(r'\sim', font_size=80).move_to(eq2[3], DOWN)
        self.play(
            FadeOut(eq1[:2], eqpi, eq1[3][1], eq1[3][3], shift=mh.diff(eq1[2], eq2[0])),
                  mh.rtransform(eq1[-1][:4], eq2[-1][:4], eq1[3][2], eq2[1][3], eq1[6], eq2[4],
                                copy_colors=True),
                  mh.stretch_replace(eq1[2], eq2[0], eq1[4], eq2[2], copy_colors=False),
                  # mh.fade_replace(eq1[5], eq2[3]),
                      eq1[5].animate.shift(shift),
                      FadeIn(eq2_1, shift=shift),
                      FadeIn(eq2[-1][-2:], shift=mh.diff(eq1[-1][-1], eq2[-1][-3])),
                      FadeIn(eq2[1][:3].set_color(col_trig), shift=mh.diff(eq1[3][2], eq2[1][3])),
            eq1[3][-1].animate.move_to(eq2[5][2]),
            run_time=1.7),
        self.remove(eq1[5], eq2_1, eq1[3][-1])
        self.add(eq2[3])

        self.wait(0.1)

        eq3_1 = MathTex(r'<', font_size=80).move_to(eq2[3], UP)
        eq3_2 = MathTex(r'\sim', font_size=80).move_to(eq2[3], DOWN)
        self.remove(eq2[3])
        self.add(eq3_2)

        self.play(mh.rtransform(eq2[1][:3], eq3[0][2:5], eq2[4][0], eq3[2][0],
                                eq2[5][3:5], eq3[3][2:4],
                                copy_colors=True),
                  mh.fade_replace(eq2[1][-1], eq3[0][-1].set_color(col_x)),
                  FadeOut(eq2[0], shift=mh.diff(eq2[1][0], eq3[0][2])),
                  FadeOut(eq2[2], shift=mh.diff(eq2[1][-1], eq3[0][-1])),
                  FadeIn(eq3[0][-2].set_color(col_num), shift=mh.diff(eq2[1][2], eq3[0][-3])),
                  FadeIn(eq3[2][-1].set_color(col_var), shift=mh.diff(eq2[4][0], eq3[2][0])),
                  mh.fade_replace(eq2[5][2], eq3[3][0].set_color(col_x)),
                  mh.fade_replace(eq2[5][-1], eq3[-1][-1].set_color(col_num)),
                  FadeOut(eq2[-1][:2]), FadeIn(eq3[0][:2]),
                  eq3_1.animate.stretch(-1, 0, about_point=(eq3_1.get_top()+eq3[1].get_top())/2),
                  FadeIn(eq3[3][1].set_color(col_num), shift=mh.diff(eq2[5][3], eq3[3][2])),
                  run_time=1.6)
        self.remove(eq3_2, eq3_1)
        self.add(eq3[1])

        self.wait(0.1)
        self.play(mh.rtransform(eq3[0][:2], eq4[0][:2], eq3[0][-5:], eq4[0][-5:],
                                eq3[1:3], eq4[1:3], eq3[3][:4], eq4[3][:4], copy_colors=True),
                  Succession(Wait(0.7), AnimationGroup(FadeIn(eq4[0][2:4], eq4[3][4].set_color(col_num)),
                                                       FadeOut(eq3[3][4]))))

        p4 = (p2+p3)/2
        eqr7 = MathTex(r'r', color=col_irr, font_size=60, stroke_width=1.5).next_to(p4, UP, buff=0.2)
        arr8 = Arrow(p4, arr3.get_end()+RIGHT*2, stroke_width=8, color=RED, buff=0.1,
                     max_stroke_width_to_length_ratio=40, max_tip_length_to_length_ratio=0.4).set_z_index(30)

        arr3_ = arr3.copy().set_opacity(low_op)
        self.play(mh.rtransform(arr3, arr8), Succession(Wait(0.4), FadeIn(eqr7)))

        txt2 = Tex(r'\sf positive exponent', font_size=50, color=RED).next_to(circ2, UP, buff=0.1)
        self.wait(0.1)
        self.play(Create(circ2, rate_func=linear, run_time=0.5), FadeIn(txt2))

        eqa1 = MathTex(r'n^a', font_size=80, color=col_irr)[0][1]
        eqa1.move_to(eq4[-1][-4:])

        self.wait(0.1)
        self.play(FadeIn(eqa1), FadeOut(eq4[-1][-4:]))

        split3 = get_split_numberline(ax1, 3)
        self.wait(0.1)
        arr3 = arr3_
        self.play(FadeOut(eqr7, txt2, circ2, eqa1), FadeIn(eq4[-1][-4:]),
                  VGroup(eq_left, txt_left2).animate.set_opacity(low_op),
                  AnimationGroup(
                  mh.rtransform(arr8, arr3, split2, split3),
                  run_time=1.5))

        p4 = ax1.n2p(1)
        split4 = get_split_numberline(ax1, 1)

        self.wait(0.1)
        self.play(mh.rtransform(split3, split4),
                  run_time=1.5)

        p5 = (p3+p4)/2
        arr9 = Arrow(p5, arr5.get_end()+LEFT, stroke_width=8, color=GREEN, buff=0.1,
                     max_stroke_width_to_length_ratio=40, max_tip_length_to_length_ratio=0.4).set_z_index(30)

        eqr7.move_to(p5, coor_mask=RIGHT)

        self.wait(0.1)
        self.play(Succession(Wait(0.8), FadeIn(eqr7)),
                  AnimationGroup(
                  mh.rtransform(arr5, arr9, copy_colors=False),
                  VGroup(txt_right2, eq_right).animate.set_opacity(1),
                      run_time=1.5),
                  )

        txt3 = Tex(r'\sf negative exponent', font_size=50, color=RED).next_to(circ2, UP, buff=0.1)
        self.wait(0.1)
        self.play(Create(circ2, rate_func=linear, run_time=0.5), FadeIn(txt3))

        self.play(FadeIn(eqa2), FadeOut(eq4[-1][-4:]))
        self.wait(0.1)
        VGroup(circ2, eq4, eqa2).set_opacity(0)

        self.wait()

class IrrationalityMeasure2(IrrationalityMeasure):
    bgcolor = GREY
    def construct(self):
        eq1, eqa2, circ2 = IrrationalityMeasure.do_anim(self, just_eq=True)
        eq2 = MathTex(r'\frac{1}{n^3\sin^2 n}', r'<', r'c', r'n^{-a}', font_size=80)
        eq2.to_edge(DOWN, buff=0.6)

        eq2_1 = MathTex(r'<', font_size=80).move_to(eq1[1], UP).stretch(-1, 0)
        eq2_2 = MathTex(r'\sim', font_size=80).move_to(eq1[1], DOWN)

        VGroup(eq1, eq2, eq2_1, eq2_2, eqa2).set_z_index(2)
        self.add(eq1, eqa2, circ2)
        box1 = SurroundingRectangle(eq2, stroke_width=0, stroke_opacity=0, fill_opacity=0.6, fill_color=BLACK,
                                   buff=0.2, corner_radius=0.15)

        self.remove(eq1[1])
        self.play(mh.rtransform(eq1[0], eq2[0], eq1[2][0], eq2[2][0], eq1[3][0], eq2[3][0],
                                eqa2, eq2[3][1:], eq2_1[0], eq2[1]),
                  FadeOut(eq1[2][1], shift=mh.diff(eq1[2][0], eq2[2][0])),
                  FadeOut(circ2, shift=mh.diff(eqa2, eq2[3][1:])),
                  FadeOut(eq2_2, shift=mh.diff(eq2_1, eq2[1])),
                  FadeIn(box1)
                  )

        self.wait()

class IrrationalityMeasureOne(IrrationalityMeasure2):
    bgcolor = GREY
    def construct(self):
        MathTex.set_default(stroke_width=1.5)
        ax, eqr, eq0 = get_numberline()
        gp1 = VGroup(ax, eqr, eq0).to_edge(DOWN, buff=0.8)
        eq0.set(font_size=55).next_to(ax.n2p(0), DOWN, buff=0.4)
        eq1 = MathTex(r'1', font_size=55, color=col_num).next_to(ax.n2p(1), DOWN, buff=0.4).set_z_index(3)
        eqnum2 = MathTex(r'2', font_size=55, color=col_num).next_to(ax.n2p(2), DOWN, buff=0.4).set_z_index(3)
        eqQ = MathTex(r'\mathbb Q', font_size=60, color=col_special).next_to(ax.n2p(1), UP, buff=0.3).set_z_index(1)
        box1 = SurroundingRectangle(ax, stroke_width=0, stroke_opacity=0, fill_opacity=0.6, fill_color=BLACK,
                                    corner_radius=0.2, buff=1.1)

        x = (2.5, 6., 6.5, 0.1, 1.4, 1.8, 2.6, 3.5)
        split1 = get_split_numberline(ax, x[0], False)
        split2 = get_split_numberline(ax, x[1], False)
        split2_ = split2.copy()
        split3 = get_split_numberline(ax, x[2], False)
        split3[:2].set_opacity(0)
        split4 = get_split_numberline(ax, x[3], False)
        split5 = get_split_numberline(ax, x[4], False)

        self.add(gp1, split1, box1)
        run_time = 2.5
        self.play(mh.rtransform(split1, split2, run_time=run_time*1.1, rate_func=mh.rate_func_quad(.1,0)))
        self.play(mh.rtransform(split2, split3, run_time=run_time * (x[2]-x[1])/(x[1]-x[0]), rate_func=linear))

        self.wait(.1)
        run_time = 2.5
        self.play(mh.rtransform(split3, split2_, run_time=run_time * (x[2]-x[1])/(x[1]-x[3]), rate_func=linear))
        self.play(mh.rtransform(split2_, split4, run_time=run_time*1.2, rate_func=mh.rate_func_quad(0,0.2)))

        tick = ax.get_tick(1).set_z_index(3)
        self.wait(0.1)
        self.play(FadeIn(tick, eq1), mh.rtransform(split4, split5))

        eq2 = MathTex(r'\min_{p\in\mathbb{Z}}', r'\left\lvert x - \frac pq \right\rvert', r'\le', r'\frac1{2q}', font_size=70).next_to(ax.get_tip(), RIGHT, buff=0.5)
        eq3 = MathTex(r'\min_{p\in\mathbb{Z}}', r'\left\lvert x - \frac pq \right\rvert', r'\le', r'\frac1{2q^1}', font_size=70).next_to(ax.get_tip(), RIGHT, buff=0.5)
        mh.rtransform.copy_colors = True
        VGroup(eq2[0][4], eq2[1][:4], eq2[1][-4:], eq2[1][-6], eq2[3][1]).set_color(col_op)
        VGroup(eq2[0][:3], eq2[0][-1]).set_color(col_special)
        eq2[1][4].set_color(col_p)
        eq2[3][:4:2].set_color(col_num)
        eq3[-1][-1].set_color(col_irr)
        VGroup(eq2[0][3], eq2[1][6], eq2[1][8], eq2[3][3]).set_color(col_x)
        eq2 = mh.eq_shadow(eq2, bg_z_index=10, fg_z_index=11, bg_stroke_width=15)
        eq3 = mh.eq_shadow(eq3, bg_z_index=10, fg_z_index=11, bg_stroke_width=15)
        eq2.next_to(ax.n2p(0), UP, buff=0.2).move_to(RIGHT*1.2, coor_mask=RIGHT)
        mh.align_sub(eq3, eq3[2], eq2[2])

        self.wait(0.1)
        self.play(FadeIn(eq2[1]))
        self.wait(0.1)
        self.play(FadeIn(eq2[0]))
        self.wait(0.1)
        self.play(FadeIn(eq2[2:]))
        self.wait(0.1)
        self.play(mh.rtransform(eq2[:3], eq3[:3], eq2[3][:], eq3[3][:-1]),
                  Succession(Wait(0.2), FadeIn(eq3[-1][-1])))

        # fade out number line section in (0,1)

        eq4 = MathTex(r'\mu', r'\ge', r'1', font_size=70).set_z_index(10)
        mh.align_sub(eq4, eq4[0], split5[0][0]).move_to(ax.n2p(x[4]), coor_mask=RIGHT)
        eq4[2].set_color(col_num)
        split6 = get_split_numberline(ax, x[4], False, left=1.)
        line0to1 = get_split_numberline(ax, 1., False)[2]
        self.add(split6[1:], line0to1)
        ax.set_opacity(0, family=False)
        self.wait(0.1)
        self.remove(*split5[:])

        eq4_1 = mh.eq_shadow(eq4.copy(), fg_z_index=40, bg_z_index=9, bg_stroke_width=0)
        eq3_1 = eq3[-1][-1].copy()
        eq3_1[1].set_z_index(39)
        eq3_1[0].set_z_index(40)
        eq4_2 = split6[0].copy()
        self.play(AnimationGroup(mh.rtransform(eq3_1, eq4_1[2][0], copy_colors=False),
                  eq4_2.animate.move_to(eq4[0], coor_mask=RIGHT),
                                 line0to1.animate().set_opacity(0.4),
                                 FadeOut(eq3),
                                 FadeIn(eq4[1]),
                                 run_time = 1.5))
                  # Succession(Wait(0.8), FadeIn(eq4[1])))
        self.remove(eq4_1[2][0])
        self.add(eq4[2])
        self.wait(0.1)
        self.play(mh.rtransform(eq4_2, split6[0]),
                  FadeOut(eq4[1:]))
        # print('mu pos:', split6[0].get_center())

        split7 = get_split_numberline(ax, 1, False, left=1., down=0.3)
        self.play(mh.rtransform(split6, split7))

        split8 = get_split_numberline(ax, x[5], False, left=1.)
        self.play(FadeIn(eqQ),
                  mh.rtransform(split7, split8))

        # irrationals have measure at least 2
        split9 = get_split_numberline(ax, x[6], False, left=1.)
        # tick2 = ax.get_tick(2).set_z_index(3)
        tick2 = tick.copy().move_to(ax.n2p(2))
        self.wait(0.1)
        self.play(mh.rtransform(split8, split9),
                  FadeIn(tick2, eqnum2))

        split10 = get_split_numberline(ax, x[1], False, left=1.)
        split11 = get_split_numberline(ax, x[2], False, left=1.)
        split11[:2].set_opacity(0)
        split10_ = split10.copy()
        split12 = get_split_numberline(ax, x[7], False, left=1.)
        run_time=1.8
        self.wait(0.1)
        self.play(mh.rtransform(split9, split10), run_time=run_time*1.1, rate_func=mh.rate_func_quad(0.1,0.))
        self.play(mh.rtransform(split10, split11), run_time=run_time*(x[2]-x[1])/(x[1]-x[6]), rate_func=linear)
        self.wait(0.1)
        run_time=0.6
        self.play(mh.rtransform(split11, split10_), run_time=run_time*(x[2]-x[1])/(x[1]-x[7]), rate_func=linear)
        self.play(mh.rtransform(split10_, split12), run_time=run_time*1.2, rate_func=mh.rate_func_quad(0,0.2))


        split13 = get_split_numberline(ax, x[7], False, left=2.)
        line1to2 = get_split_numberline(ax, 2., False, left=1.)[2]
        self.remove(split12)
        self.add(split13, line1to2)

        self.play(line1to2.animate.set_opacity(0.4))
        self.wait(0.1)

        self.wait(3)

class IrrationalityOnePf(Irrationality):
    bgcolor = BLACK

    def construct(self):
        MathTex.set_default(stroke_width=1.5, font_size=80)

        eq1 = MathTex(r'x', r'=', r'\frac{a}{b}')
        eq2 = MathTex(r'\left\lvert x - \frac{p}{q} \right\rvert', r'=', r'\left\lvert \frac{a}{b} - \frac{p}{q} \right\rvert')
        i = 4
        eq2 = VGroup(eq2[0][:i], eq2[0][i:-i], eq2[0][-i:], eq2[1], eq2[2][:i], eq2[2][i:-i], eq2[2][-i:])
        eq3 = MathTex(r'\left\lvert x - \frac{p}{q} \right\rvert', r'=', r'\frac{\left\lvert aq-bp\right\rvert}{bq}')
        eq3 = VGroup(eq3[0][:i], eq3[0][i:-i], eq3[0][-i:], *eq3[1:])
        txt1 = Tex(r'{\bf\sf Fundamental Inequality}', r' $\lvert n\rvert\ge1$', r'\sf\ for any nonzero integer ', r'$n$', font_size=70)
        txt1[1:].next_to(txt1[0], DOWN, buff=0.3)
        txt1[0].set_color(col_txt).set_stroke(width=3)
        eq4 = MathTex(r'\left\lvert x - \frac{p}{q} \right\rvert', r'\ge', r'\frac1b', r'\frac1q', font_size=80)
        eq4 = VGroup(eq4[0][:i], eq4[0][i:-i], eq4[0][-i:], *eq4[1:])
        eq5 = MathTex(r'\left\lvert x - \frac{p}{q} \right\rvert', r'\ge', r'\frac1b', r'\frac1{q^1}', font_size=80)
        eq5 = VGroup(eq5[0][:i], eq5[0][i:-i], eq5[0][-i:], *eq5[1:])

        mh.rtransform.copy_colors = True
        VGroup(eq2[1][-3::2], eq2[5][-3::2], txt1[1][1], txt1[-1]).set_color(col_x)
        VGroup(eq1[0], eq1[2][::2]).set_color(col_p)
        VGroup(eq1[2][1], eq2[::2], eq2[1][-2], eq2[5][-2], txt1[1][:3:2]).set_color(col_op)
        VGroup(txt1[1][-1]).set_color(col_num)
        txt1[2].set_color(WHITE*0.8)

        eq1.move_to(UP*0.9)
        mh.align_sub(eq2, eq2[3], eq1[1], coor_mask=UP)
        mh.align_sub(eq3, eq3[3], eq2[3], coor_mask=UP)
        pos = -2.77777778 * RIGHT + -1.60400584 * UP
        eqmu = MathTex(r'\mu', color=col_irr, font_size=70).move_to(pos)
        txt1.next_to(eq3, DOWN, buff=0.5)
        gp1 = VGroup(eq3.copy(), txt1).next_to(eqmu, UP, buff=0.5, coor_mask=UP)
        mh.align_sub(eq4, eq4[3], gp1[0][3], coor_mask=UP)
        mh.align_sub(eq5, eq5[3], eq4[3], coor_mask=UP)

        # self.add(eqmu)

        self.add(eq1)
        self.play(mh.rtransform(eq1[0][0], eq2[1][0], eq1[1], eq2[3], eq1[2][:], eq2[5][:3],
                                run_time=1.2),
                  Succession(Wait(0.7), FadeIn(eq2[::2], eq2[1][1:], eq2[3], eq2[5][3:]))
                  )
        self.wait(0.1)
        self.play(mh.rtransform(eq2[:4], eq3[:4], eq2[5][0], eq3[4][1], eq2[5][-1].copy(), eq3[4][2],
                                eq2[5][3], eq3[4][3], eq2[5][2].copy(), eq3[4][4],
                                eq2[5][-3], eq3[4][5], eq2[5][2], eq3[4][-2], eq2[5][-1], eq3[4][-1],
                                eq2[5][1], eq3[4][7]),
                  mh.rtransform(eq2[5][-2], eq3[4][-3]),
                  mh.stretch_replace(eq2[4], eq3[4][0].set_color(col_op), copy_colors=False),
                  mh.stretch_replace(eq2[6], eq3[4][6].set_color(col_op), copy_colors=False),
                  run_time=1.6
                  )

        circ = mh.circle_eq(eq3[4][:7]).set_z_index(10)
        box1 = SurroundingRectangle(txt1, stroke_width=8, stroke_opacity=1, fill_opacity=0, stroke_color=RED,
                                    buff=0.2, corner_radius=0.15)
        self.wait(0.1)
        self.play(Create(circ, rate_func=linear, run_time=0.6))

        self.wait(0.1)
        self.play(mh.rtransform(eq3, gp1[0]),
                  circ.animate.shift(mh.diff(eq3, gp1[0])),
                  Succession(Wait(0.5), FadeIn(txt1[0], box1)))
        self.wait(0.1)
        self.play(FadeIn(txt1[1:]))

        self.wait(0.1)
        eq4_1 = eq4[3].copy().move_to(eq3[3], coor_mask=RIGHT)
        eq4_2 = eq4[5][0].set_color(col_num).copy().move_to(eq3[4][:7], coor_mask=RIGHT)
        self.play(FadeOut(gp1[0][3], gp1[0][4][:7]),
                  FadeIn(eq4_1, eq4_2))

        self.wait(0.1)
        eq4[4].set_opacity(0.6)
        eq5[4].set_opacity(0.6)
        self.play(FadeOut(circ),
                  mh.rtransform(gp1[0][:3], eq4[:3], eq4_1, eq4[3], eq4_2.copy(), eq4[4][0],
                                gp1[0][4][7].copy(), eq4[4][1], gp1[0][4][8], eq4[4][2],
                                eq4_2, eq4[5][0], gp1[0][4][7], eq4[5][1], gp1[0][4][9], eq4[5][2],
                                run_time=1.4)),

        circ = mh.circle_eq(eq4[5], scale=0.5).set_z_index(10).shift(RIGHT*0.05+DOWN*0.1)
        self.wait(0.1)
        self.play(Create(circ, rate_func=linear, run_time=0.5))

        self.wait(0.1)
        self.play(mh.rtransform(eq4[:5], eq5[:5], eq4[5][:], eq5[5][:-1]),
                  Succession(Wait(0.2), FadeIn(eq5[-1][-1].set_color(col_irr))))

        self.wait()

class IrrationalityTwo(Irrationality):
    def construct(self):
        n = 7
        length = 10
        MathTex.set_default(stroke_width=1.5)
        ax1 = NumberLine(x_range=(0, 1, 1/n), stroke_width=8, length=length, include_ticks=True, include_tip=False,
                         tick_size=0.2).set_z_index(1).to_edge(DOWN, buff=1.3)
        ax2 = NumberLine(x_range=(0,1,1), stroke_width=8, length=length/n, color=RED, include_tip=False,
                         tick_size=0.1).set_z_index(1)
        ax1.ticks[1:-1].set_opacity(0)
        ax2.shift(ax1.n2p(3/n)-ax2.n2p(0)+DOWN*0.4)
        eq01 = MathTex(r'0{}', r'1', font_size=55, color=col_num).next_to(ax1.n2p(0), DOWN, buff=0.4).set_z_index(2)
        eq01[0].move_to(ax1.n2p(0), coor_mask=RIGHT)
        eq01[1].move_to(ax1.n2p(1), coor_mask=RIGHT)
        eq1 = MathTex(r'1/N', font_size=59).set_z_index(5).next_to(ax2, DOWN, buff=0.1)
        eq1[0][0].set_color(col_num)
        eq1[0][2].set_color(col_x)
        eq1[0][1].set_color(col_op)

        x = (2+0.7/n)/n

        box = SurroundingRectangle(ax1, stroke_width=0, stroke_opacity=0, fill_opacity=0.6, fill_color=BLACK,
                                   corner_radius=0.2, buff=1.1)

        self.add(ax1, box, eq01)
        self.play(ax1.ticks.animate.set_opacity(1))
        self.wait()
        self.play(FadeIn(ax2, eq1))

        dot = Dot(radius=0.15, color=RED).set_z_index(4)
        xpos = ValueTracker(0.)

        def dotfunc():
            x1 = xpos.get_value() % 1
            return dot.copy().move_to(ax1.n2p(x1))

        dot1 = always_redraw(dotfunc)
        self.wait(0.1)
        self.play(FadeIn(dot1))
        self.wait(0.1)
        dots = []
        eqx = MathTex(r'x', color=col_p, font_size=60).set_z_index(4).next_to(ax1.n2p(x), UP, buff=0.4)

        for i in range(1, n+1):
            dots.append(dot1.copy())
            self.add(dots[-1])
            anims = [xpos.animate.set_value(x*i)]
            if i == 1:
                anims.append(Succession(Wait(0.4), FadeIn(eqx)))
            self.play(*anims, run_time=1.)

        dot1.clear_updaters()
        dots.append(dot1)

        circ = mh.circle_eq(Line(ax1.n2p(0)+UP*0.3, ax1.n2p(1/n)+DOWN*0.3), scale=0.6).set_z_index(5)
        self.wait(0.1)
        self.play(Create(circ, rate_func=linear, run_time=0.6))

        # do the main calculation
        self.wait(0.1)
        eq2 = MathTex(r'\{ax\} {}', r'\{bx\}', font_size=50).next_to(ax1.n2p(0), UP, buff=0.2)
        eq3 = MathTex(r'\left\lvert \{bx\} - \{ax\} \right\rvert', r'<', r'\frac1N', font_size=60).set_z_index(5)
        # eq4 = MathTex(r'\left\{(b-a)x\right\}', r'\le', r'\frac1N', font_size=60).set_z_index(5)
        eq4 = MathTex(r'\{(b-a)x\}', r'<', r'\frac1N', font_size=60).set_z_index(5)
        eq5 = MathTex(r'\left\lvert qx - p\right\rvert', r'<', r'\frac1N', font_size=60).set_z_index(5)
        eq6 = MathTex(r'1', r'\le', r'q', r'\le', r'N', font_size=60).set_z_index(5)
        eq7 = MathTex(r'\left\lvert x - \frac{p}{q}\right\rvert', r'<', r'\frac1{qN}', r'\le', r'\frac1{q^2}', font_size=60).set_z_index(5)
        i = 1
        eq3 = VGroup(eq3[0][:i], eq3[0][i:-i], eq3[0][-i:], *eq3[1:])
        eq5 = VGroup(eq5[0][:i], eq5[0][i:-i], eq5[0][-i:], *eq5[1:])
        i = 4
        eq7 = VGroup(eq7[0][:i], eq7[0][i:-i], eq7[0][-i:], *eq7[1:])

        VGroup(eq2[0][0], eq2[0][-1], eq3[0], eq3[2]).set_color(col_op)
        VGroup(eq2[0][1], eq5[1][0], eq5[1][-1], eq6[2], eq6[4]).set_color(col_x)
        eq2[0][2].set_color(col_p)
        eq6[0].set_color(col_num)
        mh.copy_colors_eq(eq2[0], eq2[1], eq2[0][:], eq3[1][:4], eq2[0][:], eq3[1][-4:])
        eq2[0].move_to(ax1.n2p(0), coor_mask=RIGHT).shift(LEFT*0.2)
        eq2[1].move_to(ax1.n2p((n*x)%1), coor_mask=RIGHT).shift(RIGHT*0.2)
        eq2 = mh.eq_shadow(eq2, bg_z_index=9, fg_z_index=10)
        self.play(FadeIn(eq2))

        eq3.next_to(ax1, UP, buff=0.4, coor_mask=UP)
        mh.align_sub(eq4, eq4[1], eq3[3], coor_mask=UP)
        mh.align_sub(eq5, eq5[3], eq3[3], coor_mask=UP)
        mh.align_sub(eq6, eq6[3], eq5[3]).align_to(box, RIGHT).shift(LEFT*0.2)
        mh.align_sub(eq7, eq7[3], eq5[3])

        eq3_1 = mh.eq_shadow(eq3.copy(), bg_z_index=9, fg_z_index=10, bg_stroke_width=0)
        box2 = RoundedRectangle(width=box.width, height=(eq3_1.get_top() - box.get_bottom())[1]+0.4,
                                stroke_width=0, stroke_opacity=0, fill_opacity=0.6, fill_color=BLACK,
                                corner_radius=0.2).align_to(box, DOWN)

        self.wait(0.1)
        line_1 = Line(eq1[0][1].get_corner(DL), eq1[0][1].get_corner(UR), stroke_width=3.5, stroke_color=col_op)
        line_2 = Line(eq3[4][1].get_left(), eq3[4][1].get_right(), stroke_width=3.5, stroke_color=col_op)
        self.play(mh.rtransform(box, box2, eq2[0][:].copy(), eq3_1[1][-4:],
                  eq2[1][:].copy(), eq3_1[1][:4], eq1[0][0].copy(), eq3[4][0],
                                eq1[0][2].copy(), eq3[4][2], line_1, line_2,
                                copy_colors=True, run_time=1.6),
                  FadeOut(eqx),
                  Succession(Wait(0.8), FadeIn(eq3[0], eq3[2], eq3[3], eq3[1][4])))
        eq3_1.set_opacity(0)
        self.remove(line_2)
        self.add(eq3[4][1].set_color(col_op), eq3[1][:4], eq3[1][-4:])
        self.wait(0.1)
        eq4[0].move_to(eq3[1], coor_mask=RIGHT)
        # self.play(mh.rtransform(eq3[0], eq4[0], eq3[2], eq4[2]))
        self.play(AnimationGroup(
            mh.rtransform(eq3[1][0], eq4[0][0], eq3[1][-1], eq4[0][-1], eq3[1][1], eq4[0][2],
                                eq3[1][2], eq4[0][-2], eq3[1][4], eq4[0][3],
                                eq3[1][6], eq4[0][4],
                                copy_colors=True),
                  mh.rtransform(eq3[1][-2], eq4[0][-2], copy_colors=False),
                  FadeOut(eq3[1][3], target_position=eq4[0][-1]),
                  FadeOut(eq3[1][5], target_position=eq4[0][0]),
                  run_time=1.3),
            Succession(Wait(0.4), FadeIn(eq4[0][1], eq4[0][-3]))
                  )
        eq5_1 = eq5[1][0].copy().move_to(eq4[0][1:6], coor_mask=RIGHT)
        self.wait(0.1)
        self.play(FadeOut(eq4[0][1:6]), FadeIn(eq5_1))
        self.wait(0.1)
        self.play(FadeIn(eq6))
        self.wait(0.1)
        self.play(AnimationGroup(
            mh.rtransform(eq5_1, eq5[1][0], eq4[0][-2], eq5[1][1],
                                eq3[3:], eq5[3:],
                                copy_colors=True),
                  mh.stretch_replace(eq3[0], eq5[0].set_color(col_op),
                  eq3[2], eq5[2].set_color(col_op), copy_colors=False),
            run_time=1.5),
                  FadeOut(eq4[0][0], eq4[0][-1]),
        Succession(Wait(0.7), FadeIn(eq5[1][2:])))
        self.wait(0.1)
        self.play(AnimationGroup(
            mh.rtransform(eq5[1][1], eq7[1][0], eq5[1][0], eq7[1][-1],
                                eq5[1][2], eq7[1][1], eq5[1][3], eq7[1][2],
                                eq5[3], eq7[3], eq5[4][:2], eq7[4][:2], eq5[4][-1], eq7[4][-1],
                                copy_colors=True),
                  mh.rtransform(eq5[1][0].copy(), eq7[4][-2], path_arc=45*DEGREES, copy_colors=True),
                  mh.stretch_replace(eq5[0], eq7[0].set_color(col_op), eq5[2], eq7[2].set_color(col_op), copy_colors=False),
                  run_time=1.5,),
            Succession(Wait(0.7), FadeIn(eq7[1][-2].set_color(col_op))))
        self.play(AnimationGroup(
            mh.rtransform(eq7[4][:3].copy(), eq7[6][:3],
                                eq6[3], eq7[5],
                                copy_colors=True),
                  mh.rtransform(eq6[2][0], eq7[6][2]),
                  FadeOut(eq7[4][3].copy(), shift=mh.diff(eq7[4][2], eq7[6][2])),
                  FadeIn(eq7[6][-1].set_color(col_irr), shift=mh.diff(eq7[4][2], eq7[6][2])),
            run_time=1.5),
                  FadeOut(eq6[4], eq6[:2])
                  )
        self.wait()
        eq7_1 = eq7.copy().scale(1.2)
        eq8 = MathTex(r'\mu', r'\ge', r'2', font_size=60).set_z_index(2).scale(1.2)
        eq8.next_to(eq7_1, RIGHT, buff=1.4)
        VGroup(eq7_1, eq8).move_to(box2)
        eq8[0].set_color(col_irr)
        eq8[2].set_color(col_num)
        self.play(FadeOut(*dots, ax1, ax2, eq01, eq1, circ, eq2),
                  mh.rtransform(eq7, eq7_1, run_time=1.5, copy_colors=True),
                  Succession(Wait(0.8), FadeIn(eq8)))

        self.wait()

class SpacedDecimalNumber(DecimalNumber):
    def _set_submobjects_from_number(self, number):
        n = abs(number)
        self.num_decimal_places = 2 if n < 10 else 1 if n < 100 else 0
        super()._set_submobjects_from_number(number)
        s = self._get_num_string(number)
        self.remove(*(self[i] for i, c in enumerate(s) if c == ","))

class IrrationalityPiApprox(Irrationality):
    bgcolor = BLACK
    def construct(self):
        MathTex.set_default(stroke_width=1.5, font_size=80)

        r = 3
        len1 = 7
        sw1 = 8
        ax1 = NumberLine(x_range=(0, 1, 1), stroke_width=sw1, length=len1, include_ticks=True, include_tip=False,
                         tick_size=0.2).set_z_index(1).to_edge(DOWN, buff=1.3)

        eq0 = MathTex(r'0{}', r'1', font_size=55, color=col_num)

        p0 = ax1.n2p(0)
        p1 = ax1.n2p(1)

        alphaval = ValueTracker(0.)
        f = mh.rate_func_quad(0.3, 0.6)
        r0 = -ax1.n2p(0)[1]

        def bend():
            alpha = alphaval.get_value()
            theta = TAU * alpha
            b = f(alpha)**3
            len = (p1-p0)[0] * (1-b) + TAU * r * b

            if theta < 1e-6:
                eq0[0].move_to(p0+0.6*DOWN)
                eq0[1].move_to(p1+0.6*DOWN)
                return VGroup(ax1.copy(), eq0.copy())

            radius = len / theta
            posx = np.array([np.sin(theta/2), -np.cos(theta/2), 0])
            cent = posx * (r0 * (1-alpha) + r * alpha -radius)

            shape = Arc(
                radius=radius,
                start_angle=-PI / 2,
                angle=theta,
                arc_center=cent,
                num_components=64,
                stroke_width=sw1,
            )

            eq0[0].move_to(cent + DOWN * (radius+0.6))
            eq0[1].move_to(cent + np.array([np.sin(theta), -np.cos(theta), 0]) * (radius+0.6))
            eq0.set_opacity(smooth((1-alpha)*4))

            # shape.shift(posx*r-posx*radius)

            ticks = ax1.ticks
            t1 = ticks[0].copy().move_to(shape.get_start())
            t2 = ticks[0].copy().rotate(theta).move_to(shape.get_end())

            return VGroup(shape, t1, t2, eq0.copy()).set_z_index(10)

        circ = always_redraw(bend)
        eqpi = MathTex(r'\pi', font_size=180, stroke_width=4, color=col_pi).set_z_index(2)
        self.add(circ, eqpi)
        self.play(alphaval.animate.set_value(1), run_time=3, rate_func=mh.rate_func_quad(0.1, 0.2))
        circ.clear_updaters()

        #start rotating the dot around the circle

        eqn = MathTex(r'n=', r'1', font_size=80).move_to(r*0.5*UP)
        eqn[0].set_color(col_x)
        count = Integer(0, color=col_num, stroke_width=2, font_size=80)
        count.align_to(eqn[1], LEFT).align_to(eqn[1], DOWN)

        dot = Dot(radius=0.15, color=RED).set_z_index(8)
        dot.move_to(r*DOWN)
        line = DashedLine(ORIGIN, r*DOWN, stroke_width=4, stroke_color=GREY)
        line1 = Line(ORIGIN, r*DOWN, stroke_width=4, stroke_color=WHITE).set_z_index(0.5).set_opacity(0.4)
        dot0 = Dot(radius=0.05, color=GREY).set_opacity(0.5)
        dot = VGroup(dot, line, dot0)
        self.play(FadeIn(dot, line1, eqn[0], count))

        dots = []
        dots.append(dot[0].copy())
        self.add(dots[-1])
        count, count2 = (count.copy().set_value(1), count)
        eq1pi = MathTex(r'\{\pi\}', r'=', r'0.1415\cdots', font_size=60).set_z_index(11)
        eq1pi[0][::2].set_color(col_op)
        eq1pi[0][1].set_color(col_pi)
        eq1pi[2].set_color(col_num)
        theta2 = TAU*(PI-3)
        arc1 = Arc(radius=r, start_angle=-PI/2, angle=theta2, stroke_width=sw1, stroke_color=RED).set_z_index(10)
        mh.align_sub(eq1pi, eq1pi[0], np.array([np.sin(theta2/2), -np.cos(theta2/2), 0]) * (r+0.6))
        run_time=3.
        rate_func1 = mh.rate_func_quad(0.1, 0.2)
        rate_func2 = lambda t: max((rate_func1(t)*PI-3.)/(PI-3.), 0.)

        self.play(AnimationGroup(Rotate(dot, angle=TAU*PI, about_point=ORIGIN, rate_func=rate_func1),
                  FadeTransform(count2, count, rate_func=rate_func1),
                  run_time=run_time),
                  Succession(Wait(2.5), FadeIn(eq1pi, rate_func=linear, run_time=0.6)),
                  Create(arc1, run_time=run_time, rate_func=rate_func2),
                  )

        eqpi2 = MathTex(r'\pi', r'\approx', r'3', font_size=120, stroke_width=4).set_z_index(20)
        eqpi2[2].set_color(col_num)
        mh.align_sub(eqpi2, eqpi2[0], eqpi[0], aligned_edge=RIGHT)
        self.play(FadeIn(eqpi2[1:]))

        x = PI-3
        eq7pi = MathTex(r'\{-7\pi\}', r'=', r'0.00885\cdots', font_size=60).set_z_index(11)
        eq7pi[0].set_color(col_op)
        eq7pi[0][3].set_color(col_pi)
        VGroup(eq7pi[0][2], eq7pi[2]).set_color(col_num)
        eq7pi.next_to(DOWN*(r+0.2), DOWN, buff=0)

        for i in range(1,7):
            dots.append(dot[0].copy())
            self.add(dots[-1])
            count, count2 = (count.copy().set_value(i+1), count)
            anims = [AnimationGroup(Rotate(dot, angle=TAU*x, about_point=ORIGIN),
                      FadeTransform(count2, count), run_time=0.6,
                      )]
            if i == 1:
                anims.append(FadeOut(eqpi2[1:], eq1pi, arc1, run_time=0.3))
            if i == 6:
                anims.append(FadeIn(eq7pi))

            self.play(*anims)

        self.wait(0.1)

        eqpi2 = MathTex(r'\pi', r'\approx', r'\frac{22}{7}', font_size=120, stroke_width=4)
        eqpi2[2].set_color(col_num)
        eqpi2[2][2].set_color(col_op)
        mh.align_sub(eqpi2, eqpi2[0], eqpi[0], aligned_edge=RIGHT)
        eqpi2 = mh.eq_shadow(eqpi2, bg_z_index=50, fg_z_index=51, bg_stroke_width=20)
        self.play(FadeIn(eqpi2[1:]))


        self.play(*[d.animate.scale(0.6) for d in dots + [dot[0]]],
                  FadeOut(eq7pi, eqpi2[1:], rate_func=linear))
        self.wait(0.1)

        for i in range(7,113):
            dots.append(dot[0].copy())
            self.add(dots[-1])
            self.play(Rotate(dot, angle=TAU*x, about_point=ORIGIN),
                      run_time=1.99/config.frame_rate)
            count.set_value(i+1)

        eq113pi = MathTex(r'\{-113\pi\}', r'=', r'0.00003\cdots', font_size=60).set_z_index(11)
        eq113pi[0].set_color(col_op)
        eq113pi[0][5].set_color(col_pi)
        VGroup(eq113pi[0][2:5], eq113pi[2]).set_color(col_num)
        eq113pi.next_to(DOWN*(r+0.2), DOWN, buff=0)
        self.play(FadeIn(eq113pi))

        scaleval = ValueTracker(1.)
        pos0 = DOWN*r
        circ0 = circ.copy()
        dotscale = ValueTracker(1.)
        shiftzoom = ValueTracker(0.)
        ticks = circ0[1]
        txtscale = Tex(r'\sf zoom factor:', r'$\,1$', color=col_txt, font_size=80).set_z_index(20)
        txtscale.to_edge(DOWN, buff=1.4).to_edge(LEFT, buff=0.4)
        numzoom = SpacedDecimalNumber(1., color=col_x, stroke_width=1.5, font_size=80, num_decimal_places=2)
        numzoom.align_to(txtscale[1], DOWN).set_z_index(20).align_to(txtscale[1], LEFT)

        def get_scaled():
            scale1 = scaleval.get_value()
            scale2 = dotscale.get_value()

            # gp = gp1.copy().scale(scale1, about_point=pos0)
            d0 = dot[0].copy().scale(scale2)
            circ1 = circ0[0].copy().scale(scale1, about_point=pos0).set_stroke(width=sw1*scale2)
            line_1 = dot[1].copy().scale(scale1, about_point=pos0).set_stroke(width=4*scale2)
            line_2 = line1.copy().scale(scale1, about_point=pos0).set_stroke(width=4*scale2)
            eqpi1 = eqpi.copy().scale(scale1, about_point=pos0)
            dot0_1 = dot0.copy().scale(scale1, about_point=pos0)
            eqn1 = eqn[0].copy().scale(scale1, about_point=pos0)
            eqcount = count.copy().scale(scale1, about_point=pos0)
            dots2 = [d0.copy().move_to(d.get_center() * scale1 + pos0 * (1-scale1)) for d in dots]
            n1 = numzoom.copy().set_value(scale1)

            gp1 = VGroup(circ1, line_1, line_2, eqpi1, dot0_1, *dots2, ticks.copy(),
                          eqn1, eqcount).shift(shiftzoom.get_value()*UP)
            return VGroup(gp1, n1.set_z_index(100))


        self.wait(0.1)
        self.play(FadeIn(txtscale[0], numzoom), FadeOut(eq113pi))
        self.remove(circ, dot, line1, eqpi, eqn[0], count, numzoom, *dots)
        dots.append(dot[0])

        scaled = always_redraw(get_scaled)
        self.add(scaled)
        sf = 4000
        rate_func0 = mh.rate_func_quad(0.1, 0.1)
        rate_func1 = rate_func_log(sf)
        rate_func = lambda t: rate_func1(rate_func0(t))
        self.play(AnimationGroup(scaleval.animate.set_value(sf),
                  dotscale.animate.set_value(4),
                                 rate_func=rate_func),
                  shiftzoom.animate(rate_func=rate_func0).set_value(r),
                  run_time=8)
        eqpi2 = MathTex(r'\pi', r'\approx', r'\frac{355}{113}', font_size=120, stroke_width=4)
        eqpi2.to_edge(UP, buff=0.8).to_edge(RIGHT, buff=1.6)
        eqpi2[2].set_color(col_num)
        eqpi2[2][3].set_color(col_op)
        eqpi2[0].set_color(col_pi)
        eqpi2 = mh.eq_shadow(eqpi2, bg_z_index=50, fg_z_index=51, bg_stroke_width=20)
        self.play(FadeIn(eqpi2), run_time=1.5)


        self.wait()

class IrrationalityLiouville(Irrationality):
    bgcolor = GREY
    def construct(self):
        MathTex.set_default(stroke_width=1.5, font_size=80)

        txt1 = Tex(r"\sf Liouville's constant", font_size=100, color=col_txt, stroke_width=2)
        eq1 = MathTex(r'\sum_{n=1}^{\infty} 10^{-n!}', r'=', r'0.110001000000000000000001\cdots', font_size=60)
        VGroup(eq1[2], eq1[0][4:7]).set_color(col_num)
        VGroup(eq1[0][1], eq1[0][-3]).set_color(col_op)
        eq1[0][0].set_color(col_special)
        VGroup(eq1[0][2], eq1[0][-2]).set_color(col_x)
        eq1[0][-1].set_color(col_trig)
        txt1 = mh.eq_shadow(txt1)
        eq1 = mh.eq_shadow(eq1)

        eq1.next_to(txt1, DOWN, buff=0.5)
        # VGroup(eq1[3][0]).set_color
        self.add(eq1, txt1)

class IrrationalityGeneral(Irrationality):
    bgcolor = GREY
    def construct(self):
        MathTex.set_default(stroke_width=1.5)
        ax, eqr, eq0 = get_numberline(step=1)
        gp1 = VGroup(ax, eqr, eq0).to_edge(DOWN, buff=0.8)
        ax.ticks[3:].set_opacity(0)
        ax.set_opacity(0, family=False)
        eq0.set(font_size=55).next_to(ax.n2p(0), DOWN, buff=0.4)
        eqnum1 = MathTex(r'1', font_size=55, color=col_num).next_to(ax.n2p(1), DOWN, buff=0.4).set_z_index(3)
        eqnum2 = MathTex(r'2', font_size=55, color=col_num).next_to(ax.n2p(2), DOWN, buff=0.4).set_z_index(3)
        eqQ = MathTex(r'\mathbb Q', font_size=60, color=col_special).next_to(ax.n2p(1), UP, buff=0.3).set_z_index(1)
        box1 = SurroundingRectangle(ax, stroke_width=0, stroke_opacity=0, fill_opacity=0.6, fill_color=BLACK,
                                    corner_radius=0.2, buff=1.1)
        box2 = RoundedRectangle(width=box1.width, height=box1.height+0.2, stroke_width=0, stroke_opacity=0,
                                fill_opacity=0.6, fill_color=BLACK, corner_radius=0.2).align_to(box1, DOWN)

        line0 = get_split_numberline(ax, 2)[2].set_color(0.3*RED)
        split1 = get_split_numberline(ax, 2.5, shadow=False, left=2)

        self.add(gp1, box1, split1, line0, eqnum1, eqnum2, eqQ)
        brace1 = Brace(Line(ax.n2p(2), ax.n2p(6.5)), UP, buff=0.5, stroke_width=6, stroke_color=WHITE*0.8).set_z_index(50)
        txt1 = Tex(r'\sf all irrationals', font_size=60, color=col_txt).next_to(brace1, UP, buff=0.2).set_z_index(50)

        x=(2,5.5,6.2)
        x_op = np.linspace(x[0], 6.5, 101)
        opacity = np.clip((x[2] - x_op) / (x[2] - x[1]), 0, 1).tolist()

        brace1.set_sheen_direction(RIGHT)
        brace1.set_fill(opacity=opacity)
        brace1.set_stroke(opacity=opacity)

        self.play(Succession(Wait(0.4), FadeIn(brace1, txt1)),
                  split1[0].animate.set_opacity(0),
                  mh.rtransform(box1, box2))

        split2 = get_split_numberline(ax, x[0], shadow=False, left=2, down=0.3, mu_opacity=0)
        self.wait(0.1)
        self.play(mh.rtransform(split1, split2, run_time=0.5))

        xpos = ValueTracker(x[0])

        def get_split():
            x0 = xpos.get_value()
            down = min(0.3 + 0.1 * (x0-2)/(2.2-2), 0.4)
            up = down if get_split.up else 0.4
            split = get_split_numberline(ax, x0, shadow=False, left=2, down=down, up=up, mu_opacity=0)
            split[1].set_opacity(np.clip((x[2] - x0) / (x[2] - x[1]), 0, 1))
            return split
        get_split.up = False


        self.remove(split2)
        split3 = always_redraw(get_split)
        self.add(split3)
        self.play(xpos.animate.set_value(x[2]), run_time=5, rate_func=linear)
        self.wait(0.1)
        self.play(xpos.animate(rate_func=mh.rate_func_quad(0, 0.6), run_time=1).set_value(4.25))

        gp2 = VGroup(ax, eqr, eq0, split3, line0, eqnum1, eqnum2, eqQ, brace1, txt1, box2)
        pos = gp2.get_center()
        self.play(gp2.animate.to_edge(DOWN, buff=-0.4))
        self.wait(0.1)
        self.play(gp2.animate.move_to(pos))

        self.wait(0.1)
        txt2 = Tex(r'\sf almost', r' all', color=col_txt, font_size=60).set_z_index(50)
        txt2[1].next_to(txt2[0], DOWN, buff=0.2)
        txt2.next_to(ax.n2p(2), UP, buff=0.4)
        get_split.up=True
        self.play(xpos.animate(rate_func=mh.rate_func_quad(0, 0.2), run_time=3).set_value(2.),
                  Succession(Wait(2.3), FadeOut(brace1, txt1)),
                  Succession(Wait(2.3), FadeIn(txt2))
                  )
        self.play(FadeOut(txt2))
        self.wait(0.1)
        box2.set_opacity(0)

        print('top', eqQ.get_top())

        self.wait(0.1)
        pos = -5.19172448e-02 * RIGHT +  -7.90768807e-01 * UP
        box2.set_opacity(0.6)
        txt2_1 = Tex(r'\sf almost', r' all ', r'$u$', color=col_txt, font_size=70).set_z_index(50)
        mh.align_sub(txt2_1, txt2_1[:2], pos)
        txt2_1[2].set_color(col_p)
        self.add(txt2_1)
        self.wait(0.1)
        self.play(mh.rtransform(txt2_1[:2], txt2[:], run_time=1.4),
                  FadeOut(txt2_1[2]))

        self.wait(0.1)
        eqpi = MathTex(r'\pi?', font_size=70, color=col_pi).set_z_index(20)
        eqpi[0][1].set_color(RED)
        eqpi.next_to(ax.n2p(3.5), UP, buff=0.6)
        self.play(xpos.animate(rate_func=smooth, run_time=1).set_value(3.5),
                  Succession(Wait(0.5), FadeIn(eqpi)))

        self.wait(1.9)

class Champernowne(Irrationality):
    bgcolor = GREY
    def construct(self):
        MathTex.set_default(stroke_width=1.5, font_size=60)
        txt1 = Tex(r"\sf Champernowne constant", font_size=80, color=col_txt, stroke_width=2)
        txt1 = mh.eq_shadow(txt1, bg_stroke_width=12)
        eq1 = MathTex(r'C_{10}', r'=', r'0.1234567891011121314151617181920212223242526')
        eq1.to_edge(LEFT, buff=0.5).next_to(txt1, DOWN, buff=0.25, coor_mask=UP)
        eq1[2].set_color(col_num)
        eq1[0].set_color(col_WVD)
        eq2_1 = VGroup(*eq1[2][2:11], *[eq1[2][i:i+2] for i in range(11, len(eq1[2]), 2)])
        eq2 = eq2_1.copy().arrange(RIGHT, buff=0.3, center=False).align_to(eq1, LEFT).set_opacity(0)

        w = 8
        eq2 = mh.eq_shadow(eq2, bg_stroke_width=w)
        eq2_1 = mh.eq_shadow(eq2_1, bg_stroke_width=w)
        eq1 = mh.eq_shadow(eq1, bg_stroke_width=w)

        self.add(eq2, txt1)
        self.wait(0.1)
        self.play(UpdateFromAlphaFunc(eq2, lambda m, a: m[:int(20*a)].set_opacity(1)), run_time=1.5,
                  rate_func=linear)
        eq2.set_opacity(1)
        self.wait(0.1)
        self.play(mh.rtransform(eq2, eq2_1))
        self.wait(0.1)
        self.play(FadeIn(eq1[0], eq1[1], eq1[2][:2]))
        self.wait()

class IrrationalityAA(Irrationality):
    bgcolor = BLACK
    def construct(self):
        MathTex.set_default(stroke_width=1.5, font_size=80)
        bottom = -1.5931921 * UP

        eq1 = MathTex(r'U', r'{\sf\ uniform\ on\ }', r'[0,1]')
        eq2 = MathTex(r'2U', r'{\sf\ uniform\ on\ }', r'[0,2]')
        eq3 = MathTex(r'3U', r'{\sf\ uniform\ on\ }', r'[0,3]')
        eq4 = MathTex(r'\vdots', r'\vdots', r'\vdots')
        eq5 = MathTex(r'\{U\}', r'{\sf\ uniform\ on\ }', r'[0,1]')
        eq6 = MathTex(r'\{2U\}', r'{\sf\ uniform\ on\ }', r'[0,1]')
        eq7 = MathTex(r'\{3U\}', r'{\sf\ uniform\ on\ }', r'[0,1]')
        eq11 = MathTex(r'd(U)', r'{\sf\ uniform\ on\ }', r'[0,1/2]')
        eq12 = MathTex(r'd(2U)', r'{\sf\ uniform\ on\ }', r'[0,1/2]')
        eq13 = MathTex(r'd(3U)', r'{\sf\ uniform\ on\ }', r'[0,1/2]')
        eq8 = MathTex(r'\frac1{d(U)^b}', r'+', r'\frac1{2^a d(2U)^b}', r'+', r'\frac1{3^a d(3U)^b}', r'+', r'\cdots')
        eq9 = MathTex(r'\sum_{n=1}^{\infty}', r'\frac1{n^ad(nU)^b}')
        eq10 = MathTex(r'\sum_{n=1}^{\infty}', r'\frac1{n^ad(nU)^b}', r'<', r'\infty')
        txt1 = Tex(r'\sf almost surely', color=col_txt, font_size=70)
        eq14 = MathTex(r'\sum_{n=1}^{\infty}', r'\frac1{n^ad(nu)^b}', r'<', r'\infty')
        txt2 = Tex(r'\sf almost all ', r'$u$', color=col_txt, font_size=70)
        eq15 = MathTex(r'n^ad(nu)^b', r'<', r'1')
        txt3 = Tex(r'\sf finitely often', color=col_txt, font_size=70)
        eq16 = MathTex(r'n^a\left\lvert nu-m\right\rvert^b', r'<', r'1')
        eq17 = MathTex(r'\left\lvert nu-m\right\rvert', r'<', r'\frac1{n^{\frac ab} }')
        eq18 = MathTex(r'\left\lvert u-\frac mn\right\rvert', r'<', r'\frac1{n^{\frac ab+1} }')
        i = 3
        eq18 = VGroup(eq18[0][:i], eq18[0][i:-i], eq18[0][-i:], *eq18[1:])
        eq19 = MathTex(r'\frac1{n^r}')

        mh.rtransform.copy_colors = True
        VGroup(eq1[0], txt2[1]).set_color(col_p)
        VGroup(eq1[1]).set_color(col_txt)
        VGroup(eq1[2][1::2], eq8[0][0], eq8[2][0], eq8[4][0],
               eq8[2][2], eq8[4][2], eq9[0][-1], eq11[2][5], eq12[2][5], eq13[2][5]).set_color(col_num)
        VGroup(eq8[0][1], eq8[2][1], eq8[4][1], eq9[0][1],
               eq11[2][4], eq12[2][4], eq13[2][4]).set_color(col_op)
        VGroup(eq8[0][-1], eq8[2][-1], eq8[4][-1], eq8[2][3], eq8[4][3]).set_color(col_irr)
        VGroup(eq9[0][0], eq10[-1]).set_color(col_special)
        VGroup(eq9[0][2], eq9[1][2], eq9[1][5], eq16[0][-3]).set_color(col_x)

        center = UP*0.9

        eq1.move_to(center)
        mh.align_sub(eq2, eq2[1], eq1[1]).shift(DOWN*1.2)
        gp1 = VGroup(eq1.copy(), eq2).move_to(center+UP*0.3, coor_mask=UP)
        mh.align_sub(eq3, eq3[1], eq2[1]).shift(DOWN*1.2)
        gp2 = VGroup(*gp1[:2].copy(), eq3).move_to(center+UP*0.6, coor_mask=UP)
        mh.align_sub(eq4, eq4[0], eq3[1]).shift(DOWN*1.2)
        eq4[0].move_to(eq3[0], coor_mask=RIGHT)
        eq4[1].move_to(eq3[1], coor_mask=RIGHT)
        eq4[2].move_to(eq3[2], coor_mask=RIGHT)
        gp3 = VGroup(*gp2[:3].copy(), eq4)#.move_to(center+UP*0.4, coor_mask=UP)
        mh.align_sub(eq5, eq5[1], gp3[0][1])
        mh.align_sub(eq6, eq6[1], gp3[1][1])
        mh.align_sub(eq7, eq7[1], gp3[2][1])
        mh.align_sub(eq11, eq11[1], gp3[0][1])
        mh.align_sub(eq12, eq12[1], gp3[1][1])
        mh.align_sub(eq13, eq13[1], gp3[2][1])
        eq8.move_to(center)
        eq9.move_to(center)
        eq10.move_to(center).shift(LEFT*1)
        txt1.next_to(eq10, DOWN, buff=0.3).align_to(eq10, RIGHT)
        mh.align_sub(eq14, eq14[2], eq10[2], coor_mask=UP).shift(LEFT*1.1)
        mh.align_sub(txt2, txt2[0][0], txt1[0][0])
        mh.align_sub(eq15, eq15[1], eq14[2])
        txt3.next_to(eq15[-1][-1], RIGHT, buff=0.4)
        mh.align_sub(eq16, eq16[1], eq15[1])
        mh.align_sub(eq17, eq17[1], eq16[1]).align_to(eq16, RIGHT)
        mh.align_sub(eq18, eq18[3], eq17[1]).align_to(eq17, RIGHT)
        mh.align_sub(eq19, eq19[0][1], eq18[4][1])
        eq19[0][-1].move_to(eq18[4][-5:], coor_mask=RIGHT).set_color(col_irr)
        # VGroup(eq15, txt3).move_to(RIGHT*0.3, coor_mask=RIGHT)

        # mh.align_sub()

        # self.add(Line(bottom+LEFT*4,bottom+RIGHT*4))

        self.add(eq1)
        # add a second equation and transform the first into the second
        eq1_ = eq1.copy()
        self.play(eq1.animate.move_to(gp1[0]),
                  mh.rtransform(eq1_[0][0], eq2[0][1], eq1_[1], eq2[1],
                                eq1_[2][:3], eq2[2][:3], eq1_[2][4], eq2[2][4]),
                  mh.fade_replace(eq1_[2][3], eq2[2][3].set_color(col_num)),
                  FadeIn(eq2[0][0].set_color(col_num), shift=mh.diff(eq1_[0][0], eq2[0][1])))
        self.wait(0.1)
        # add a third equation and transform the second into the third
        eq2_ = eq2.copy()
        self.play(eq2.animate.move_to(gp2[1]),
                  eq1.animate.move_to(gp2[0]),
                  mh.rtransform(eq2_[0][1], eq3[0][1], eq2_[1], eq3[1],
                                eq2_[2][:3], eq3[2][:3], eq2_[2][4], eq3[2][4]),
                  mh.fade_replace(eq2_[2][3], eq3[2][3].set_color(col_num)),
                  mh.fade_replace(eq2_[0][0], eq3[0][0].set_color(col_num)),
                  )
        self.play(eq1.animate.move_to(gp3[0]),
                  eq2.animate.move_to(gp3[1]),
                  eq3.animate.move_to(gp3[2]),
                  FadeIn(eq4))#, shift=mh.diff(eq3[1], eq4[1])*UP))

        # modulo 1
        self.wait(0.1)
        self.play(mh.rtransform(eq1[0][0], eq5[0][1], eq1[1:], eq5[1:]),
                  Succession(Wait(0.3), FadeIn(eq5[0][::2].set_color(col_op))))
        self.wait(0.1)
        self.play(mh.rtransform(eq2[0][:], eq6[0][1:3], eq2[1], eq6[1],
                                eq2[2][:3], eq6[2][:3], eq2[2][4], eq6[2][4]),
                  Succession(Wait(0.3), AnimationGroup(mh.fade_replace(eq2[2][3], eq6[2][3].set_color(col_num)))),
                  Succession(Wait(0.3), FadeIn(eq6[0][::3].set_color(col_op))),
                  Succession(Wait(1), AnimationGroup(
                      mh.rtransform(eq3[0][:], eq7[0][1:3], eq3[1], eq7[1],
                                    eq3[2][:3], eq7[2][:3], eq3[2][4], eq7[2][4]),
                  )),
                  Succession(Wait(1.3), AnimationGroup(mh.fade_replace(eq3[2][3], eq7[2][3].set_color(col_num)))),
                  Succession(Wait(1.3), FadeIn(eq7[0][::3].set_color(col_op))),
                  )

        self.play(mh.rtransform(
            eq5[0][1], eq11[0][2], eq6[0][1:3], eq12[0][2:4], eq7[0][1:3], eq13[0][2:4],
            eq5[1], eq11[1], eq6[1], eq12[1], eq7[1], eq13[1],
            eq5[2][:4], eq11[2][:4], eq6[2][:4], eq12[2][:4], eq7[2][:4], eq13[2][:4],
            eq5[2][-1], eq11[2][-1], eq6[2][-1], eq12[2][-1], eq7[2][-1], eq13[2][-1]),
                  mh.stretch_replace(eq5[0][0], eq11[0][1], eq6[0][0], eq12[0][1], eq7[0][0], eq13[0][1],
                                     eq5[0][-1], eq11[0][-1], eq6[0][-1], eq12[0][-1], eq7[0][-1], eq13[0][-1]),
            FadeIn(VGroup(eq11[0][0], eq12[0][0], eq13[0][0]).set_color(col_op)),
        Succession(Wait(0.3), FadeIn(eq11[2][3:-1], eq12[2][3:-1], eq13[2][3:-1])))

        self.wait(0.1)
        self.play(FadeOut(eq11[1:], eq12[1:], eq13[1:], eq4),
                  mh.rtransform(eq11[0][:], eq8[0][2:-1], eq12[0][:], eq8[2][4:-1],
                                eq13[0][:], eq8[4][4:-1], run_time=2),
                  Succession(Wait(1.5), FadeIn(eq8[1], eq8[3], eq8[5:],
                                               eq8[0][:2], eq8[0][-1],
                                               eq8[2][:4], eq8[2][-1],
                                               eq8[4][:4], eq8[4][-1])),)

        self.wait(0.1)
        eq9_1 = eq9[1][2:4].copy()
        eq9_2 = eq9[1][6].set_color(col_x).copy()
        self.play(AnimationGroup(
            mh.rtransform(eq8[0][:2], eq9[1][:2], eq8[0][2:4], eq9[1][4:6], eq8[0][4:], eq9[1][7:]),
            mh.rtransform(eq8[2][:2], eq9[1][:2], eq8[2][3:6], eq9[1][3:6], eq8[2][-3:], eq9[1][-3:]),
            mh.rtransform(eq8[4][:2], eq9[1][:2], eq8[4][3:6], eq9[1][3:6], eq8[4][-3:], eq9[1][-3:]),
            mh.fade_replace(eq8[2][2], eq9[1][2], coor_mask=RIGHT),
            mh.fade_replace(eq8[4][2:4], eq9_1, coor_mask=RIGHT),
            mh.fade_replace(eq8[2][6], eq9[1][6], coor_mask=RIGHT),
            mh.fade_replace(eq8[4][6], eq9_2, coor_mask=RIGHT),
            run_time=1.7),
            FadeOut(eq8[1::2], eq8[-1]),
            Succession(Wait(1), FadeIn(eq9[0]))
                  )
        self.remove(eq9_1, eq9_2)

        self.wait(0.1)
        self.play(mh.rtransform(eq9[:], eq10[:-2]),
                  Succession(Wait(0.3), FadeIn(eq10[-2:])))
        self.play(FadeIn(txt1))

        eqab = MathTex(r'a', r'>', r'b', r'>', r'1', font_size=70)
        eqab[::2].set_color(col_irr)
        eqab[-1].set_color(col_num)

        eqab.move_to(eq13[0][1]).to_edge(RIGHT, buff=1.5).to_edge(UP, buff=1)
        rect3 = SurroundingRectangle(eqab, buff=0.2, stroke_width=6, stroke_opacity=1, fill_opacity=0, stroke_color=RED, corner_radius=0.15)

        self.wait(0.1)
        self.play(FadeIn(eqab, rect3))
        self.wait(0.1)
        self.play(mh.rtransform(eq10[0], eq14[0], eq10[2:], eq14[2:],
                                eq10[1][:-3], eq14[1][:-3], eq10[1][-2:], eq14[1][-2:],
                                txt1[0][:6], txt2[0][:6]),
                  FadeOut(txt1[0][6:]),
                  FadeIn(txt2[0][6:], txt2[1]),
                  mh.stretch_replace(eq10[1][-3], eq14[1][-3], copy_colors=True),)
        self.wait(0.1)
        self.play(FadeOut(eq14[0], eq14[1][:2]),
                  mh.rtransform(eq14[1][2:], eq15[0][:], eq14[2], eq15[1]),
                  mh.fade_replace(eq14[3], eq15[2].set_color(col_num), coor_mask=RIGHT),
                  FadeIn(txt3))
        self.wait(0.1)
        self.play(mh.rtransform(eq15[0][:2], eq16[0][:2], eq15[0][4:6], eq16[0][3:5],
                                eq15[0][7], eq16[0][8], eq15[1:], eq16[1:]),
                  FadeOut(eq15[0][2], shift=mh.diff(eq15[0][3], eq16[0][2])),
                  mh.stretch_replace(eq15[0][3], eq16[0][2].set_color(col_op)),
                  mh.stretch_replace(eq15[0][6], eq16[0][7].set_color(col_op)),
                  Succession(Wait(0.3), FadeIn(eq16[0][5:7]))
                  )
        self.wait(0.1)
        self.play(AnimationGroup(mh.rtransform(eq16[0][2:8], eq17[0][:],
                                eq16[2][0], eq17[2][0], eq16[1], eq17[1],
                                ),
                  mh.stretch_replace(eq16[0][-1], eq17[2][-1], copy_colors=True),
                                 mh.rtransform(eq16[0][0], eq17[2][2], path_arc=45*DEGREES),
                  mh.stretch_replace(eq16[0][1], eq17[2][3], path_arc=45*DEGREES, copy_colors=True),
                                 run_time=1.5),
                  Succession(Wait(0.7), FadeIn(eq17[2][1].set_color(col_op), eq17[2][-2].set_color(col_op))))
        self.wait(0.1)
        eq18[-1][-1].set_color(col_num)
        self.play(AnimationGroup(
            mh.stretch_replace(eq17[0][0], eq18[0].set_color(col_op),
                                     eq17[0][-1], eq18[2].set_color(col_op)),
                  mh.rtransform(eq17[0][2:5], eq18[1][:3], eq17[0][1], eq18[1][-1],
                                eq17[1], eq18[3], eq17[2][:6], eq18[4][:6]),
                  mh.rtransform(eq17[0][1].copy(), eq18[4][2], path_arc=45*DEGREES),
            run_time=1.7),
                  Succession(Wait(0.9), FadeIn(eq18[1][-2].set_color(col_op), eq18[-1][-2:])))

        eqr = MathTex(r'r', r'>', r'2', font_size=70).move_to(eqab)
        eqr[0].set_color(col_irr)
        eqr[2].set_color(col_num)
        self.wait(0.1)
        self.play(FadeOut(eq18[-1][-5:], eqab), FadeIn(eq19[-1][-1], eqr))
        self.wait(0.1)
        print('almost all', txt2[0].get_center())
        txt2.set_opacity(0)

        self.wait(2)

class IrrationalityPiHistory(Irrationality):
    bgcolor = GREY
    def construct(self):
        MathTex.set_default(stroke_width=1.5, font_size=40)
        history_table = [
            [ Tex(r'1953'), Tex(r'Mahler'), MathTex(r'\mu(\pi) < 30') ],
            [ Tex(r'1974'), Tex('Mignotte'), MathTex(r'\mu(\pi) < 20') ],
            [ Tex(r'1982'), Tex(r'Chudnovsky'), MathTex(r'\mu(\pi) \le 19.8899944\cdots') ],
            [ Tex(r'1991'), Tex(r'Hata'), MathTex(r'\mu(\pi) < 13.398')],
            [ Tex(r'1993'), Tex(r'Hata'), MathTex(r'\mu(\pi) \le 8.016045\cdots')],
            [ Tex(r'2008'), Tex(r'Salikhov'), MathTex(r'\mu(\pi) \le 7.606308\cdots')],
            [ Tex(r'2019'), Tex(r'Zeilberger,\\ ', r'Zudilin'), MathTex(r'\mu(\pi) \le 7.103205334137\cdots')],
            [ Tex(r'2026\\ ', r'Sep'), Tex(r'Bai'), MathTex(r'\mu(\pi) < 7.101862832357')],
            [ Tex(r'2026\\ ', r'Oct'), Tex(r'OpenAI'), MathTex(r'\mu(\pi) = 2')],

            # [ Tex(r'1968'), Tex(r'M. Mignotte'), MathTex(r'\mu(\pi) \leq 20') ],
            # [ Tex(r'1976'), Tex(r'M. Mignotte'), MathTex(r'\mu(\pi) \leq 15') ],
            # [ Tex(r'1988'), Tex(r'M. Hata'), MathTex(r'\mu(\pi) \leq 13.41782') ],
            # [ Tex(r'1996'), Tex(r'M. Hata'), MathTex(r'\mu(\pi) \leq 12.9229') ],
            # [ Tex(r'2008'), Tex(r'M. Hata'), MathTex(r'\mu(\pi) \leq 11.86') ],
            # [ Tex(r'2019'), Tex(r'M. Hata'), MathTex(r'\mu(\pi) \leq 7.103205334137\dots')
        ]
        tl = mh.pos(UP*0.95+LEFT*0.95)

        for i in range(len(history_table)):
            row = history_table[i]
            for _ in row[1]: _.to_edge(LEFT)

        w = [max(*[row[j].width for row in history_table])+0.2 for j in range(3)]

        x=(0, 0.4, 0.6)
        box = Rectangle(stroke_width=0, stroke_opacity=0, fill_color=BLACK,
                        fill_opacity=1, width=config.frame_width * x[2], height=config.frame_height)
        box.to_edge(LEFT, buff=0)
        x_op = np.linspace(x[0], x[2], 101)
        x_op = np.clip((x[2] - x_op) / (x[2] - x[1]), 0, 1)
        # x_op = np.sqrt(1-(1-x_op)**2)
        opacity=map(mh.rate_func_quad(0.2, 0), x_op)
        box.set_sheen_direction(RIGHT)
        box.set_fill(opacity=opacity)

        pos_row = tl
        gp = VGroup()
        for i in range(len(history_table)):
            row = history_table[i]
            row[0][0].set_color(col_num)
            row[2][0][0].set_color(col_irr)
            row[2][0][2].set_color(col_pi)
            row[2][0][5:].set_color(col_num)
            row[0].set_color(col_x)
            row[1].set_color(col_txt)
            h0 = max(*[row[j].height for j in range(3)]) + 0.2
            pos_row += h0 * DOWN
            row[0].next_to(pos_row, RIGHT, buff=0).set_z_index(1)
            row[1].next_to(pos_row+w[0]*RIGHT, RIGHT, buff=0).set_z_index(1)
            row[2].next_to(pos_row+(w[0]+w[1])*RIGHT, RIGHT, buff=0)
            # if len(row[0]) > 0: row[0][1:].shift(RIGHT*0.1)
            for j in range(3):
                row[j] = mh.eq_shadow(row[j], bg_stroke_width=6)
            gp += VGroup(*row)
        gp.move_to(ORIGIN, coor_mask=UP)

        anims = []
        self.wait(0.1)
        for i, row in enumerate(gp[:]):
            eq_ = row.copy().scale(1.6)
            eq_[2].next_to(eq_[1], RIGHT, buff=0.5)
            if len(eq_[0]) > 1:
                eq_[0][1].next_to(eq_[0][0], LEFT, buff=0.2)
                mh.align_sub(eq_[0], eq_[0][0][0], eq_[1][0][0], coor_mask=UP, aligned_edge=DOWN)
            eq_.to_edge(DOWN, buff=0.7).next_to(mh.pos(RIGHT), buff=-0.1, coor_mask=RIGHT)
            anims.append(eq_.animate(rate_func=mh.rate_func_quad(0,0.4)).move_to(ORIGIN, coor_mask=RIGHT))
            self.play(*anims)
            self.wait(0.1)

            anims = [mh.rtransform(eq_, row, run_time=1.)]
            if i == 0:
                anims.append(FadeIn(box))
            if i == len(gp)-2:
                self.play(*anims)
                self.wait(0.1)
                anims = []

        # for i in range(1, len(gp)):

        self.wait()
