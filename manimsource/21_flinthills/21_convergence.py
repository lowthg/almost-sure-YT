from manim import *
import sys
from manim import ManimColor

sys.path.append('../../')
import manimhelper as mh

col_psi = (RED-WHITE)*0.8 + WHITE
col_x = (BLUE-WHITE)*0.7 + WHITE
col_p = (GREEN-WHITE)*0.9 + WHITE
col_num = (TEAL_E - WHITE) * 0.5 + WHITE
col_special = (PURPLE - WHITE) * 0.25 + (TEAL_E - WHITE) * 0.25 + WHITE
col_i = (YELLOW - WHITE) * 0.3 + WHITE
col_WVD = (ORANGE-WHITE)*0.9 + WHITE
col_op = (PURPLE-WHITE) * 0.5 + WHITE
col_var = col_special
col_eq = (col_op+WHITE)*0.5
col_txt2 = (YELLOW-WHITE) * 0.5 + WHITE
col_ft = YELLOW_B * 0.5 + ORANGE * 0.5
col_angle = YELLOW
col_trig = PURPLE_A#*0.5+WHITE*0.5
col_txt = ManimColor( r'#FFAC2B')
col_pi = col_special * 0.5 + ORANGE * 0.5
col_int = col_op
col_a = col_num
col_irr = YELLOW


class ConvergenceFH(Scene):
    bgcolor = GREY
    trcolor = BLACK
    def __init__(self, *args, **kwargs):
        config.background_color = self.trcolor if config.transparent else self.bgcolor
        Scene.__init__(self, *args, **kwargs)

    def construct(self):
        MathTex.set_default(stroke_width=2, font_size=80)

        eq1 = MathTex(r'\mu(\pi)<\frac52', r'\Rightarrow{}', r'{\sf Flint\ Hills\ converges}').to_edge(UP, buff=0.5)

        eq1[2].set_color(col_txt)
        eq1[0][0].set_color(col_irr)
        eq1[0][2].set_color(col_pi)
        eq1[0][5::2].set_color(col_num)
        eq1[0][6].set_color(col_op)

        eq1.to_edge(DOWN, buff=1)

        eq1 = mh.eq_shadow(eq1)
        self.add(eq1)
        # self.wait()


class ConvergenceFHCopilot(ConvergenceFH):
    bgcolor = GREY
    trcolor = BLACK

    def show_step(self, heading, *mobjects):
        if self.mobjects:
            self.play(*(FadeOut(mobject) for mobject in self.mobjects))
        title = Text(heading, font_size=40, color=col_txt).to_edge(UP, buff=0.45)
        self.play(FadeIn(title), *(FadeIn(mobject) for mobject in mobjects))
        self.wait(0.5)

    def construct(self):
        MathTex.set_default(stroke_width=1.5)

        series = MathTex(
            r'\sum_{n=1}^{\infty}\frac{1}{n^3\sin^2 n}',
            font_size=72,
        ).move_to(UP * 1.15)
        claim = MathTex(
            r'\mu(\pi)<\frac52',
            r'\quad\Longrightarrow\quad',
            r'\sum_{n=1}^{\infty}\frac{1}{n^3\sin^2 n}<\infty',
            font_size=48,
        ).scale_to_fit_width(12).move_to(DOWN * 0.6)
        claim[0].set_color(col_irr)
        claim[2].set_color(col_special)
        choose_r = MathTex(
            r'\text{Choose }r\text{ with }\mu(\pi)<r<\frac52.',
            font_size=42,
        ).move_to(DOWN * 2)
        self.show_step('Flint Hills series', series, claim, choose_r)

        alpha = MathTex(
            r'\alpha=\frac1\pi,\qquad \mu(\alpha)=\mu(\pi)',
            font_size=54,
        ).move_to(UP * 1.8)
        bound_intro = Text(
            'The irrationality measure gives a constant c > 0 such that',
            font_size=30,
            color=col_txt,
        ).move_to(UP * 0.65)
        bound = MathTex(
            r'\lVert q\alpha\rVert\ge c q^{1-r}\qquad(q\ge1)',
            font_size=56,
        ).move_to(DOWN * 0.35)
        notation = Text(
            'Here ||x|| is the distance from x to the nearest integer.',
            font_size=26,
            color=col_txt,
        ).move_to(DOWN * 1.65)
        self.show_step(
            'Turn the exponent bound into spacing',
            alpha,
            bound_intro,
            bound,
            notation,
        )

        block = MathTex(
            r'I_N=\{n:N\le n<2N\},\qquad N=2^k',
            font_size=54,
        ).move_to(UP * 1.7)
        separated = MathTex(
            r'\{n\alpha\}\ (n\in I_N)\text{ and }0'
            r'\text{ are }\delta\text{-separated}',
            font_size=42,
        ).scale_to_fit_width(12).move_to(UP * 0.55)
        spacing = MathTex(
            r'\delta\gtrsim N^{1-r}',
            r'\quad\Longrightarrow\quad',
            r'\sum_{n\in I_N}\frac1{\lVert n\alpha\rVert^2}'
            r'\lesssim\delta^{-2}\lesssim N^{2r-2}',
            font_size=40,
        ).scale_to_fit_width(12).move_to(DOWN * 0.65)
        packing_note = Text(
            'The spacing bound controls the sum of inverse-square distances.',
            font_size=26,
            color=col_txt,
        ).move_to(DOWN * 1.8)
        spacing[0].set_color(col_irr)
        self.show_step(
            'Group terms into dyadic blocks',
            block,
            separated,
            spacing,
            packing_note,
        )

        sine_bound = MathTex(
            r'|\sin n|=\sin\!\bigl(\pi\lVert n\alpha\rVert\bigr)'
            r'\ge 2\lVert n\alpha\rVert',
            font_size=48,
        ).scale_to_fit_width(12).move_to(UP * 1.7)
        block_bound = MathTex(
            r'\sum_{n\in I_N}\frac1{n^3\sin^2 n}'
            r'\lesssim N^{-3}\sum_{n\in I_N}\frac1{\lVert n\alpha\rVert^2}'
            r'\lesssim N^{2r-5}',
            font_size=38,
        ).scale_to_fit_width(12).move_to(UP * 0.35)
        dyadic_sum = MathTex(
            r'\sum_{k\ge0} 2^{k(2r-5)}<\infty',
            font_size=58,
        ).move_to(DOWN * 1.05)
        conclusion = Text(
            'Since r < 5/2, the geometric series converges.',
            font_size=32,
            color=col_txt,
        ).move_to(DOWN * 2.2)
        dyadic_sum.set_color(col_special)
        self.show_step(
            'Sum the block estimates',
            sine_bound,
            block_bound,
            dyadic_sum,
            conclusion,
        )
        self.wait(2)

class ConvergenceProof(Scene):
    def construct(self):
        MathTex.set_default(stroke_width=1.5)
        eq1 = MathTex(r"\sum_{n=1}^\infty", r"\frac{1}{n^a d(nx)^b}",
                      font_size=100).set_z_index(1)
        eq2 = MathTex(r"\sum_{K\le n<2K}", r"\frac{1}{n^a d(nx)^b}",
                      font_size=100).set_z_index(1)

        mh.align_sub(eq2, eq2[1], eq1[1])

        eq1[0][0].set_color(col_special)
        VGroup(eq1[0][1], eq1[0][3], eq2[0][0], eq2[0][2], eq2[0][4]).set_color(col_op)
        VGroup(eq1[0][2], eq2[0][1], eq2[0][3], eq2[0][6]).set_color(col_x)
        VGroup(eq1[0][4], eq2[0][5]).set_color(col_num)

        for eq in (eq1, eq2):
            eq[1][0].set_color(col_num)
            VGroup(eq[1][1], eq[1][4]).set_color(col_op)
            VGroup(eq[1][2], eq[1][6]).set_color(col_x)
            VGroup(eq[1][3], eq[1][-1]).set_color(col_irr)
            eq[1][7].set_color(col_p)

        self.add(eq1)
        self.wait(0.1)

        circle = mh.circle_eq(eq1[1][4:-1], color=RED).set_z_index(2)

        self.play(Create(circle))
        self.wait(0.1)
        self.play(FadeOut(circle))
        self.wait(0.1)

        self.play(
            FadeOut(eq1[0][0], eq1[0][3:]),
            Succession(Wait(0.3),
                       mh.rtransform(eq1[0][1], eq2[0][0],
                                     eq1[0][2], eq2[0][3],
                                     eq1[1], eq2[1], run_time=1.2)),
            Succession(Wait(0.5),
                       FadeIn(eq2[0][1:3], eq2[0][4:]))
        )
        self.wait(0.1)

        # n is bounded by K
        eq3 = MathTex(r"\sum_{K\le n<2K}", r"\frac{1}{K^a d(nx)^b}",
                      font_size=100).set_z_index(1)
        eq4 = MathTex(r"\frac{1}{K^a}", r"\sum_{K\le n<2K}",
                      r"\frac{1}{d(nx)^b}",
                      font_size=100).set_z_index(1)

        mh.align_sub(eq3, eq3[0], eq2[0])
        mh.align_sub(eq4, eq4[1], eq3[0], coor_mask=UP)

        eq3[1][2].set_color(col_x)
        VGroup(eq4[0][0], eq4[2][0]).set_color(col_num)
        VGroup(eq4[0][1], eq4[2][1]).set_color(col_op)

        self.play(
            mh.fade_replace(eq2[1][2], eq3[1][2]),
            mh.rtransform(eq2[0], eq3[0],
                          eq2[1][:2], eq3[1][:2],
                          eq2[1][3:], eq3[1][3:],
                          copy_colors=True, run_time=1.2)
        )
        self.wait(0.1)

        self.play(
            mh.rtransform(eq3[0], eq4[1],
                          eq3[1][:2], eq4[2][:2],
                          eq3[1][4:], eq4[2][2:],
                          copy_colors=True, run_time=1.5),
            mh.rtransform(eq3[1][2:4], eq4[0][2:],
                          copy_colors=True, run_time=1.5),
            Succession(Wait(0.5), FadeIn(eq4[0][:2]))
        )

        self.wait(0.1)

        # irrationality measure bound for x

        eq5 = MathTex(r"\mu(x)<r", font_size=80).set_z_index(1)
        eq6 = MathTex(r"\left|x-\frac{p}{q}\right|", r"\ge",
                      r"\frac{c}{q^r}", font_size=80).set_z_index(1)

        eq5.move_to(DOWN)
        mh.align_sub(eq6, eq6[1], eq5[0][4], coor_mask=UP)
        eq6.move_to(ORIGIN, coor_mask=RIGHT)

        VGroup(eq5[0][0], eq5[0][5], eq6[2][-1]).set_color(col_irr)
        VGroup(eq5[0][2], eq6[0][4]).set_color(col_p)
        VGroup(eq5[0][4], eq6[0][5], eq6[0][7],
               eq6[1], eq6[2][1], eq6[0][:3], eq6[0][-3:]).set_color(col_op)
        VGroup(eq6[0][6], eq6[0][8], eq6[2][2]).set_color(col_x)
        eq6[2][0].set_color(col_var)

        self.play(
            eq4.animate(run_time=1.5).scale(0.7).move_to(UP * 1.7),
            Succession(Wait(0.5), FadeIn(eq5))
        )
        self.wait(0.1)

        self.play(
            FadeOut(eq5[0][:2], eq5[0][3:5]),
            Succession(Wait(0.3),
                       mh.rtransform(eq5[0][2], eq6[0][4],
                                     eq5[0][5], eq6[2][-1],
                                     run_time=1.2)),
            Succession(Wait(0.5),
                       FadeIn(eq6[0][:4], eq6[0][5:], eq6[1], eq6[2][:-1]))
        )
        self.wait(0.1)

        eq7 = MathTex(r"|qx-p|", r"\ge", r"cq^{1-r}",
                      font_size=80).set_z_index(1)
        mh.align_sub(eq7, eq7[1], eq6[1])

        VGroup(eq7[0][0], eq7[0][3], eq7[0][5],
               eq7[1], eq7[2][3]).set_color(col_op)
        VGroup(eq7[0][1], eq7[0][4], eq7[2][1]).set_color(col_x)
        eq7[0][2].set_color(col_p)
        eq7[2][0].set_color(col_var)
        eq7[2][2].set_color(col_num)
        eq7[2][4].set_color(col_irr)

        self.play(
            FadeOut(eq6[0][7], eq6[2][1]),
            Succession(Wait(0.3),
                       mh.rtransform(eq6[0][8], eq7[0][1],
                                     eq6[0][4:7], eq7[0][2:5],
                                     eq6[1], eq7[1],
                                     eq6[2][0], eq7[2][0],
                                     eq6[2][2], eq7[2][1],
                                     eq6[2][3], eq7[2][4],
                                     run_time=1.2)),
            Succession(Wait(0.3),
                       mh.stretch_replace(eq6[0][:4], eq7[0][0],
                                          eq6[0][9:], eq7[0][5],
                                          run_time=1.2)),
            Succession(Wait(0.5), FadeIn(eq7[2][2:4]))
        )
        self.wait(0.1)

        # use bound q < 2K

        eq8 = MathTex(r"q\le 2K", font_size=80).set_z_index(1)
        eq8.next_to(eq7, DOWN, buff=0.6)

        VGroup(eq8[0][0], eq8[0][3]).set_color(col_x)
        eq8[0][1].set_color(col_op)
        eq8[0][2].set_color(col_num)

        self.play(FadeIn(eq8))
        self.wait(0.1)

        eq9 = MathTex(r"|qx-p|", r"\ge", r"c_2 K^{1-r}",
                      font_size=80).set_z_index(1)
        mh.align_sub(eq9, eq9[1], eq7[1])

        eq9[2][0].set_color(col_var)
        VGroup(eq9[2][1], eq9[2][3]).set_color(col_num)
        eq9[2][2].set_color(col_x)
        eq9[2][4].set_color(col_op)
        eq9[2][5].set_color(col_irr)

        k_copy = eq9[2][2].copy()

        self.play(
            FadeOut(eq8[0][:2]),
            Succession(Wait(0.3),
                       mh.rtransform(eq7[:2], eq9[:2],
                                     eq7[2][0], eq9[2][0],
                                     eq7[2][2:], eq9[2][3:],
                                     eq8[0][3], k_copy,
                                     copy_colors=True, run_time=1.2)),
            Succession(Wait(0.3),
                       AnimationGroup(
                           *mh.fade_replace(eq7[2][1], eq9[2][2]),
                           FadeOut(eq8[0][2],
                                   shift=mh.diff(eq8[0][2], eq9[2][:2])),
                           run_time=1.2)),
            Succession(Wait(0.5), FadeIn(eq9[2][1]))
        )
        self.remove(k_copy)
        self.wait(0.1)

        # fractional parts at least some distance apart
        eq10 = MathTex(r"|\{mx\}-\{nx\}|", font_size=80).set_z_index(1)
        eq11 = MathTex(r"|\{mx\}-\{nx\}|", r"=", r"|(m-n)x-q|",
                       font_size=80).set_z_index(1)

        eq10.next_to(eq9, DOWN, buff=0.6).move_to(ORIGIN, coor_mask=RIGHT)
        mh.align_sub(eq11, eq11[0], eq10, coor_mask=UP)

        VGroup(eq10[0][:2], eq10[0][4:7], eq10[0][9:]).set_color(col_op)
        VGroup(eq10[0][2], eq10[0][7]).set_color(col_x)
        VGroup(eq10[0][3], eq10[0][8]).set_color(col_p)

        VGroup(eq11[1], eq11[2][7]).set_color(col_op)
        eq11[2][8].set_color(col_x)

        self.play(FadeIn(eq10))
        self.wait(0.1)

        x_copy = eq11[2][6].copy()

        self.play(
            mh.rtransform(eq10[0], eq11[0], copy_colors=True, run_time=1.5),
            mh.rtransform(eq10[0][0].copy(), eq11[2][0],
                          eq10[0][2].copy(), eq11[2][2],
                          eq10[0][5].copy(), eq11[2][3],
                          eq10[0][7].copy(), eq11[2][4],
                          eq10[0][3].copy(), eq11[2][6],
                          eq10[0][8].copy(), x_copy,
                          eq10[0][-1].copy(), eq11[2][-1],
                          copy_colors=True, run_time=1.5),
            Succession(Wait(0.5),
                       FadeIn(eq11[1], eq11[2][1], eq11[2][5], eq11[2][7:9]))
        )
        self.remove(x_copy)
        self.wait(0.1)

        eq12 = MathTex(r"|\{mx\}-\{nx\}|", r"\ge", r"c_2 K^{1-r}",
                       font_size=80).set_z_index(1)
        eq12.move_to((eq9.get_center() + eq11.get_center()) / 2)
        self.play(
            FadeOut(eq9[0], eq11[1:]),
            Succession(Wait(0.3),
                       mh.rtransform(eq11[0], eq12[0],
                                     eq9[1:], eq12[1:],
                                     copy_colors=True, run_time=1.2))
        )
        self.wait(0.1)

        # fade in circle
        r = 2.7
        cent = RIGHT * 3.7
        sw = 8

        def c2p(x):
            theta = TAU * x
            return cent + r * np.array([np.sin(theta), -np.cos(theta), 0.])

        circ = Arc(radius=r, start_angle=-PI/2, angle=TAU,
                   arc_center=cent, num_components=64,
                   stroke_width=sw, color=WHITE).set_z_index(1)

        tick = Line(c2p(0) + DOWN * 0.2, c2p(0) + UP * 0.2,
                    stroke_width=sw, color=WHITE).set_z_index(2)

        zero = MathTex(r"0", font_size=55, color=col_num).set_z_index(2)
        zero.move_to(c2p(0) + DOWN * 0.6)

        eqs = VGroup(eq4, eq12)

        xmin = -config.frame_x_radius + 0.4
        xmax = circ.get_left()[0] - 0.8
        scale = min(1., (xmax - xmin) / eqs.width)

        dot = Dot(radius=0.15, color=RED).set_z_index(3).move_to(c2p(0))

        self.play(
            eqs.animate(run_time=1.5).scale(scale).to_edge(LEFT, buff=0.4),
            Succession(Wait(0.5), FadeIn(circ, tick, zero, dot))
        )
        self.wait(0.1)

        # show multiples of x around the circle
        K1 = 4
        K2 = 20
        x = 1.01 / np.sqrt(2)/4

        dots = VGroup()

        def label_pos(t):
            return cent + (c2p(t) - cent) * (r - 0.8) / r

        label1 = MathTex(r"Kx", font_size=55).set_z_index(4)
        label1[0][0].set_color(col_x)
        label1[0][1].set_color(col_p)
        label1.move_to(label_pos(K1 * x))

        label2 = MathTex(r"(K+1)x", font_size=55).set_z_index(4)
        label2[0][1].set_color(col_x)
        label2[0][2].set_color(col_op)
        label2[0][3].set_color(col_num)
        label2[0][5].set_color(col_p)
        label2.move_to(label_pos((K1 + 1) * x))

        for n in range(K1, K2 + 1):
            if n == K1:
                self.play(
                    Rotate(dot, angle=TAU * ((K1 * x) % 1),
                           about_point=cent, run_time=1.5),
                    Succession(Wait(0.5), FadeIn(label1))
                )
            elif n == K1 + 1:
                self.play(
                    Rotate(dot, angle=TAU * x,
                           about_point=cent, run_time=1.5),
                    Succession(Wait(0.5), FadeIn(label2))
                )
            elif n == K1 + 2:
                self.play(
                    Rotate(dot, angle=TAU * x,
                           about_point=cent, run_time=1),
                    FadeOut(label1, label2)
                )
            else:
                self.play(
                    Rotate(dot, angle=TAU * x,
                           about_point=cent, run_time=0.4,
                           rate_func=mh.rate_func_quad(0.2,0.2))
                )

            dots.add(dot.copy())
            self.add(dots[-1])
            self.wait(0.1)
        self.remove(dot)

        col_d = RED

        eq13 = MathTex(r"d", r"=", r"c_2 K^{1-r}",
                       font_size=80).scale(scale).set_z_index(1)
        eq14 = MathTex(r"|\{mx\}-\{nx\}|", r"\ge", r"d",
                       font_size=80).scale(scale).set_z_index(1)

        eq13[0].set_color(col_d)
        eq13[1].set_color(col_op)

        shift = UP * 0.45
        mh.align_sub(eq13, eq13[1], eq12[1])
        eq13.shift(shift + DOWN * 1.15)

        mh.align_sub(eq14, eq14[1], eq12[1])
        eq14.shift(shift)

        self.play(
            eq12.animate(run_time=1.5).shift(shift),
            mh.rtransform(eq12[2].copy(), eq13[2],
                          copy_colors=True, run_time=1.5),
            Succession(Wait(0.5), FadeIn(eq13[:2]))
        )
        self.wait(0.1)

        self.play(
            FadeOut(eq12[2]),
            Succession(Wait(0.3),
                       mh.rtransform(eq12[:2], eq14[:2],
                                     eq13[0].copy(), eq14[2],
                                     copy_colors=True, run_time=1.2))
        )
        self.wait(0.1)