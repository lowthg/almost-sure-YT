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

class IrrationalityMeasure(Irrationality):
    bgcolor = BLACK
    def construct(self):
        eq1 = self.do_anim(just_eq=True)

        xmax = 6.3
        low_op=0.2

        ax1 = NumberLine(x_range=(0,xmax, 10), stroke_width=8, length=10, include_ticks=True, include_tip=True,
                         tip_width=DEFAULT_ARROW_TIP_LENGTH*1.4, tip_height=DEFAULT_ARROW_TIP_LENGTH*1.4)
        ax1.ticks.set_z_index(4)
        ax1.shift(UP)
        mh.rtransform.copy_colors = False
        # xmax1 = (ax1.get_tip().get_left() - ax1.n2p(0))[0] / (ax1.n2p(1) - ax1.n2p(0))[0]
        ax1.get_tip().set_stroke(width=0)
        p_right = ax1.get_tip().get_left()

        eqr = MathTex(r'r', color=col_irr, font_size=60, stroke_width=1.5)
        eqr.next_to(ax1.get_right(), RIGHT, buff=0.5)
        eq0 = MathTex(r'0', font_size=50, stroke_width=1).next_to(ax1.n2p(0), DOWN, buff=0.4)


        p1 = ax1.n2p(2.5)
        parr1 = p1
        dir1 = UP * 1.8 + LEFT * 1.5
        parr2 = ax1.n2p(1.3)
        dir2 = p1 + dir1 - parr2
        parr3 = ax1.n2p(4.5)
        dir3 = dir1 + LEFT*0.5
        dir6 = (dir3 + parr3 - p1)*0.9
        line1 = Line(p1+UP*0.4, p1+DOWN*0.4, stroke_width=8, color=YELLOW).set_z_index(30)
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

        line_left = Line(ax1.n2p(0), p1, stroke_width=8, color=RED).set_z_index(2)
        txt_left = Tex(r'\sf infinitely many', font_size=55, color=col_txt)
        txt_left.next_to(arr3.get_center(), LEFT, buff=0).set_z_index(2).shift(DOWN*0.4)

        line_right = Line(p1, p_right, stroke_width=8, color=GREEN).set_z_index(2)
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
        self.play(FadeIn(line1, arr1, eqr1))
        self.wait(0.1)
        self.play(FadeIn(line_left, rate_func=linear),
                  mh.rtransform(arr1, arr2),)
        self.wait(0.1)
        self.play(FadeIn(arr3, txt_left))
        self.wait(0.1)
        self.play(mh.rtransform(eqr1, eqr4, arr2, arr4, run_time=1.4),
                  Succession(Wait(0.4), FadeIn(line_right, rate_func=linear)))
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
        p3 = ax1.n2p(3)
        line2 = Line(p2+UP*0.4, p2+DOWN*0.4, stroke_width=8, color=YELLOW).set_z_index(30)
        line3 = Line(p3+UP*0.4, p3+DOWN*0.4, stroke_width=8, color=col_num).set_z_index(29)
        line_left2 = Line(ax1.n2p(0), p2, stroke_width=8, color=RED).set_z_index(2)
        line_right2 = Line(p2, p_right, stroke_width=8, color=GREEN).set_z_index(2)

        eqmu1 = MathTex(r'\mu', font_size=70, color=col_irr).set_z_index(2.1).next_to(line2, UP, buff=0.2)
        eqfrac1 = MathTex(r'5/2', font_size=70, color=col_num).set_z_index(2).next_to(line3, UP, buff=0.2)
        eqmu1 = mh.eq_shadow(eqmu1, bg_z_index=3, fg_z_index=4, bg_stroke_width=14)
        eqfrac1[0][1].set_color(col_op)
        self.wait(0.1)
        self.play(FadeOut(arr7, txt1[::2], circ),
                  mh.rtransform(txt1[1][0], eqmu1[0][0], line1, line2,
                                line_left, line_left2, line_right, line_right2, run_time=1.5),
                  Succession(Wait(0.7), FadeIn(line3, eqfrac1)))

        # self.wait(0.1)
        # self.play(FadeIn(eqr7))

        gp_right = VGroup(eq_right, txt_right2, arr5)
        self.play(gp_right.animate.set_opacity(low_op))

        eq2 = MathTex(r'\left\lvert\sin p\right\rvert', r'\lesssim', r'c', r'\frac{1}{q^{r-1}}', font_size=80)
        eq2 = VGroup(eq2[0][:1], eq2[0][1:-1], eq2[0][-1:], *eq2[1:])
        eq2[:4:2].set_color(col_op)
        eq2[-1][-1].set_color(col_num)
        mh.align_sub(eq2, eq2[-1][1], eq1[-1][1], coor_mask=UP).shift(RIGHT*0.6)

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

        eq3 = MathTex(r'\frac1{\sin^2 n}', r'\gtrsim', r'c_2', r'n^{2r-2}', font_size=80)
        mh.align_sub(eq3, eq3[1], eq2[3])
        eq3[0][0].set_color(col_num)
        eq3[0][1].set_color(col_op)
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
        eq4 = MathTex(r'\frac1{n^3\sin^2 n}', r'\gtrsim', r'c_2', r'n^{2r-5}', font_size=80)
        mh.align_sub(eq4, eq4[1], eq3[1])
        eq4[0][2].set_color(col_x)
        eq4[0][3].set_color(col_num)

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

        circ = mh.circle_eq(eq4[-1][-4:], scale=0.6).set_z_index(10)
        txt2 = Tex(r'\sf positive exponent', font_size=50, color=RED).next_to(circ, UP, buff=0.1)
        self.wait(0.1)
        self.play(Create(circ, rate_func=linear, run_time=0.5), FadeIn(txt2))

        eqa1 = MathTex(r'n^a', font_size=80, color=col_irr)[0][1]
        eqa1.move_to(eq4[-1][-4:])

        self.wait(0.1)
        self.play(FadeIn(eqa1), FadeOut(eq4[-1][-4:]))

        line_left3 = Line(ax1.n2p(0), p3, stroke_width=8, color=RED).set_z_index(2)
        line_right3 = Line(p3, p_right, stroke_width=8, color=GREEN).set_z_index(2)

        self.wait(0.1)
        arr3 = arr3_
        self.play(FadeOut(eqr7, txt2, circ, eqa1), FadeIn(eq4[-1][-4:]),
                  VGroup(eq_left, txt_left2).animate.set_opacity(low_op),
                  AnimationGroup(
                  VGroup(eqmu1, line2).animate.shift(p3-p2),
                  mh.rtransform(arr8, arr3, line_left2, line_left3, line_right2, line_right3),
                  run_time=1.5))

        p4 = ax1.n2p(1)
        line_left4 = Line(ax1.n2p(0), p4, stroke_width=8, color=RED).set_z_index(2)
        line_right4 = Line(p4, p_right, stroke_width=8, color=GREEN).set_z_index(2)

        self.wait(0.1)
        self.play(mh.rtransform(line_left3, line_left4, line_right3, line_right4),
                  VGroup(eqmu1, line2).animate.shift(p4-p3),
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

        txt3 = Tex(r'\sf negative exponent', font_size=50, color=RED).next_to(circ, UP, buff=0.1)
        self.wait(0.1)
        self.play(Create(circ, rate_func=linear, run_time=0.5), FadeIn(txt3))

        eqa1 = MathTex(r'n^{-a}', font_size=80)[0][1:]
        eqa1[1].set_color(col_irr)
        eqa1.move_to(eq4[-1][-4:])
        self.play(FadeIn(eqa1), FadeOut(eq4[-1][-4:]))

        self.wait()