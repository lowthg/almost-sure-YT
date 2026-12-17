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

        circle = mh.circle_eq(eq1[1][5:-1], color=RED).set_z_index(2)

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
        cent = RIGHT * 3.15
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

        K1 = 4
        K2 = 20
        x = 1.01 / np.sqrt(2)/4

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
        label2.move_to(label_pos((K1 + 1) * x)).shift(RIGHT*0.5)

        total = 1.5 + 1.5 + 1 + (K2-K1-2)*0.4 + 0.2
        theta0 = TAU * ((K1 * x) % 1)
        theta1 = TAU * x
        theta2 = theta0 + theta1 * (K2-K1)
        dots = VGroup(*[dot.copy().rotate(theta1*n+theta0, about_point=cent) for n in range(0, K2-K1 + 1)])
        rate_func0 = mh.rate_func_quad(0.2, 0.2)
        def rate_func1(u):
            u *= total
            if u < 1.5:
                res = rate_func0(u / 1.5) * theta0
            elif u < 3.1:
                res =  smooth(max((u-1.6)/1.5,0)) * theta1 + theta0
            elif u < 4.2:
                res = smooth((u-3.2)/1)*theta1 + theta0 + theta1
            else:
                i = int((u-4.2)/0.4)
                v = (u-4.2)/0.4 - i
                res = smooth(v) * theta1 + theta0 + (i+2) * theta1
            # print(res/theta2)
            return min(res / theta2,1)

        anims = [
            Succession(Wait(1.5), FadeIn(dots[0], run_time=0.1)),
            Succession(Wait(3.1), FadeIn(dots[1], run_time=0.1)),
            Rotate(dot, angle=theta2, rate_func=rate_func1, run_time=total, about_point=cent)
        ]
        for i in range(2, K2-K1+1):
            anims.append(Succession(Wait(4.2 + (i-2)*0.4), FadeIn(dots[i], run_time=0.01)))
        over = VGroup(label1.copy().set_color(BLACK).set_stroke(width=4).set_z_index(10),
                      label2.copy().set_color(BLACK).set_stroke(width=4).set_z_index(10))
        t = total/2

        over2 = eq12[2].copy().shift(shift).set_color(BLACK).set_z_index(10).set_stroke(width=4)
        eq13_1 = eq13[0].copy().set_z_index(11).set_opacity(0)
        self.play(*anims,
                  Succession(Wait(0.5), FadeIn(label1)),
                  Succession(Wait(2.1), FadeIn(label2)),
                  Succession(Wait(3.7), FadeIn(over)),
                  Succession(Wait(t), AnimationGroup(
                      eq12.animate(run_time=1.5).shift(shift),
                      mh.rtransform(eq12[2].copy(), eq13[2],
                                    copy_colors=True, run_time=1.5),
                      Succession(Wait(0.5), FadeIn(eq13[:2]))
                  ), Wait(0.3), AnimationGroup(
                      FadeIn(over2),
                      Succession(Wait(0.3),
                                 eq13_1.animate(run_time=1.2).set_opacity(1000).move_to(eq14[2])),
                                 # mh.rtransform(
                                 #     # eq12[:2], eq14[:2],
                                 #               eq13_1, eq14[2].set_z_index(11),
                                 #               copy_colors=True, run_time=1.2))
                  ))
                  )
        self.remove(dot, over, label1, label2, over2, eq13_1)
        eq12.set_opacity(0)
        mh.copy_colors_eq(eq12[:2], eq14[:2])
        eq14[2].set_color(col_d)
        self.add(eq14)
        self.wait(0.1)

        # self.play(
        #     FadeOut(eq12[2]),
        #     Succession(Wait(0.3),
        #                mh.rtransform(eq12[:2], eq14[:2],
        #                              eq13[0].copy(), eq14[2],
        #                              copy_colors=True, run_time=1.2))
        # )
        # self.wait(0.1)

        # sort dots on right semicircle
        vals = sorted(t for n in range(K1, K2 + 1)
                      if 0 < (t := (n*x) % 1) <= 0.5)
        vals.insert(0, 0.)

        def get_arc(t1, t2):
            return Arc(radius=r, start_angle=TAU*t1-PI/2,
                       angle=TAU*(t2-t1), arc_center=cent,
                       stroke_width=sw*1.5, color=RED,
                       num_components=16).set_z_index(2.5)

        def arc_label_pos(t1, t2):
            return cent + (c2p((t1+t2)/2) - cent) * (r-0.85)/r

        arc = get_arc(vals[0], vals[1])

        eq15 = MathTex(r"\ge", r"d", font_size=55).set_z_index(4)
        eq15.move_to(arc_label_pos(vals[0], vals[1]))

        self.play(Create(arc))
        self.wait(0.1)

        self.play(
            mh.rtransform(eq14[1:].copy(), eq15[:],
                          copy_colors=True, run_time=1.2)
        )
        self.wait(0.1)

        for i in range(1, len(vals)-1):
            def move_arc(mob, alpha):
                t1 = interpolate(vals[i-1], vals[i], alpha)
                t2 = interpolate(vals[i], vals[i+1], alpha)
                mob[0].become(get_arc(t1, t2))
                mob[1].move_to(arc_label_pos(t1, t2))

            self.play(
                UpdateFromAlphaFunc(VGroup(arc, eq15), move_arc),
                run_time=0.8 if i == 1 else 0.5
            )
            self.wait(0.1)

        self.play(FadeOut(arc, eq15))
        self.wait(0.1)

        # cumulative lower bounds on distance from zero
        labels = VGroup()

        for i, t in enumerate(vals[1:], 1):
            num = str(i) if i > 1 else ""
            label = MathTex(r"\ge " + num + "d", font_size=42).set_z_index(4)

            label[0][0].set_color(col_op)
            label[0][-1].set_color(col_d)
            if i > 1:
                label[0][1:-1].set_color(col_num)

            u = (c2p(t)-cent)
            if i == 1 or i >= 9:
                label.move_to(cent + u * (r+0.4)/r)
            elif i == 2:
                mh.align_sub(label, label[0][0], cent + u * (r + 0.5) / r)
            elif 3 <= i <= 7:
                mh.align_sub(label, label[0][0], cent+u*(r+0.4)/r)
            elif i == 8:
                label.move_to(cent + u * (r+0.5)/r)

            labels.add(label)

        self.play(FadeIn(*labels))

        self.wait(0.1)

        self.play(eq4.animate.scale(1.3, about_edge=LEFT), run_time=1)
        self.wait(0.1)

        eq16 = MathTex(r"\frac{1}{K^a}", r"\sum_{m\ge 1}",
                       r"\frac{1}{(md)^b}",
                       font_size=70*scale*1.3).set_z_index(1)
        mh.align_sub(eq16, eq16[1][0], eq4[1][0])

        VGroup(eq16[1][1], eq16[2][3]).set_color(col_x)
        eq16[1][2].set_color(col_op)
        eq16[1][3].set_color(col_num)
        eq16[2][4].set_color(col_d)

        self.play(
            FadeOut(eq4[1][1:3], eq4[1][4:],
                    eq4[2][2], eq4[2][5]),
            Succession(Wait(0.3),
                       mh.rtransform(eq4[0], eq16[0],
                                     eq4[1][0], eq16[1][0],
                                     eq4[2][:2], eq16[2][:2],
                                     eq4[2][3], eq16[2][2],
                                     eq4[2][6:], eq16[2][5:],
                                     eq14[2][0].copy(), eq16[2][4],
                                     copy_colors=True, run_time=1.2)),
            Succession(Wait(0.3),
                       AnimationGroup(
                           *mh.fade_replace(eq4[1][3], eq16[1][1]),
                           *mh.fade_replace(eq4[2][4], eq16[2][3]),
                           run_time=1.2)),
            Succession(Wait(0.5), FadeIn(eq16[1][2:]))
        )
        self.wait(0.1)

        # label left semicircle

        vals_left = sorted((t for n in range(K1, K2+1)
                            if (t := (n*x) % 1) > 0.5), reverse=True)

        labels_left = VGroup()

        for i, t in enumerate(vals_left, 1):
            num = str(i) if i > 1 else ""
            label = MathTex(r"\ge " + num + "d", font_size=42).set_z_index(4)

            label[0][0].set_color(col_op)
            label[0][-1].set_color(col_d)
            if i > 1:
                label[0][1:-1].set_color(col_num)

            u = c2p(t) - cent
            if i == 1:
                label.move_to(cent + u * (r+0.4)/r)
            elif i == 8:
                label.move_to(cent + u * (r+0.5)/r)
            else:
                mh.align_sub(label, label[0][-1], cent + u * (r+0.4)/r)

            labels_left.add(label)

        self.play(
            FadeOut(*labels),
            Succession(Wait(0.5), FadeIn(*labels_left))
        )
        self.wait(0.1)

        num2 = MathTex(r"2", font_size=70*scale*1.3,
                       color=col_num).set_z_index(1)
        num2.move_to(eq16[2][0])

        self.play(*mh.fade_replace(eq16[2][0], num2[0][0]))
        self.remove(num2[0][0])
        eq16[2][0].become(num2[0][0])
        self.add(eq16[2][0])
        self.wait(0.1)

        self.play(FadeOut(*labels_left))
        self.wait(0.1)

        # bound sum
        fs = 70*scale*1.3

        eq17 = MathTex(r"\frac{2}{K^a d^b}", r"\sum_{m\ge 1}",
                       r"\frac{1}{m^b}", font_size=fs).set_z_index(1)
        mh.align_sub(eq17, eq17[1][0], eq16[1][0])

        self.play(
            FadeOut(eq16[2][2], eq16[2][5]),
            Succession(Wait(0.3),
                       mh.rtransform(eq16[0][0], eq17[2][0],
                                     eq16[0][1:], eq17[0][1:4],
                                     eq16[1], eq17[1],
                                     eq16[2][0], eq17[0][0],
                                     eq16[2][1], eq17[2][1],
                                     eq16[2][3], eq17[2][2],
                                     eq16[2][4], eq17[0][4],
                                     eq16[2][6].copy(), eq17[0][5],
                                     eq16[2][6], eq17[2][3],
                                     copy_colors=True, run_time=1.2))
        )
        self.wait(0.1)

        eq18 = MathTex(r"\frac{2}{K^a d^b}", r"\zeta(b)",
                       font_size=fs).set_z_index(1)
        mh.align_sub(eq18, eq18[0], eq17[0])
        eq18.move_to(eq17, coor_mask=RIGHT)

        eq18[1][0].set_color(col_psi)

        self.play(
            FadeOut(eq17[1], eq17[2][:-1]),
            Succession(Wait(0.3), AnimationGroup(
                       mh.rtransform(eq17[0], eq18[0], copy_colors=True),
                       mh.stretch_replace(eq17[2][-1], eq18[1][2], copy_colors=True),
                       FadeIn(eq18[1][:2], eq18[1][3], shift=mh.diff(eq17[2][-1], eq18[1][2])),
                       run_time=1.2))
        )
        self.wait(0.1)

        eq19 = MathTex(r"\frac{c_3}{K^{a+b(1-r)}}",
                       font_size=fs).set_z_index(1)
        mh.align_sub(eq19, eq19[0][2], eq18[0][1], coor_mask=UP)
        eq19.move_to(eq18, coor_mask=RIGHT)

        eq19[0][0].set_color(col_var)
        eq19[0][1].set_color(col_num)
        eq19[0][5].set_color(col_op)

        k_copy = eq19[0][3].copy()

        self.play(
            FadeOut(eq14, eq13[:2], eq13[2][:2],
                    eq18[0][4], eq18[1]),
            Succession(Wait(0.3), AnimationGroup(
                mh.rtransform(eq18[0][1:4], eq19[0][2:5],
                              eq18[0][5], eq19[0][6],
                              eq13[2][2], k_copy,
                              eq13[2][3:], eq19[0][8:11],
                              copy_colors=True),
                *mh.fade_replace(eq18[0][0], eq19[0][:2]),
                FadeIn(eq19[0][7], eq19[0][11],
                       shift=mh.diff(eq13[2][3:], eq19[0][8:11])),
                run_time=1.2)),
            Succession(Wait(0.5), FadeIn(eq19[0][5]))
        )
        self.remove(k_copy)
        self.wait(0.1)

        eq20 = MathTex(r"\frac{c_3}{K^{b(1+a/b-r)}}",
                       font_size=fs).set_z_index(1)
        mh.align_sub(eq20, eq20[0][2], eq19[0][2])

        eq20[0][9].set_color(col_op)

        self.play(
            mh.rtransform(eq19[0][:4], eq20[0][:4],
                          eq19[0][4], eq20[0][8],
                          eq19[0][5], eq20[0][7],
                          eq19[0][6:9], eq20[0][4:7],
                          eq19[0][6].copy(), eq20[0][10],
                          eq19[0][9:], eq20[0][11:],
                          copy_colors=True, run_time=1.5),
            Succession(Wait(0.5), FadeIn(eq20[0][9]))
        )
        self.wait(0.1)

        # put bound back into the sum

        eq21 = MathTex(r"\sum_{K\le n<2K}", r"\frac{1}{n^a d(nx)^b}",
                       r"\le", r"\frac{c_3}{K^{b(1+a/b-r)}}",
                       font_size=80).set_z_index(1)

        mh.copy_colors_eq(eq2[:], eq21[:2])
        eq21[2].set_color(col_op)

        self.play(
            FadeOut(circ, dots, tick, zero),
            Succession(Wait(0.3),
                       mh.rtransform(eq20[0], eq21[3],
                                     copy_colors=True, run_time=1.2)),
            Succession(Wait(0.7), FadeIn(eq21[:3]))
        )
        self.wait(0.1)

        eq_bound = MathTex(r"\mu<r<1+a/b", font_size=60).set_z_index(1)

        VGroup(eq_bound[0][0], eq_bound[0][2],
               eq_bound[0][6], eq_bound[0][8]).set_color(col_irr)
        VGroup(eq_bound[0][1], eq_bound[0][3],
               eq_bound[0][5], eq_bound[0][7]).set_color(col_op)
        eq_bound[0][4].set_color(col_num)

        box = SurroundingRectangle(eq_bound, color=RED, stroke_width=6, corner_radius=0.2,
                                   fill_opacity=0, buff=0.2).set_z_index(1)

        VGroup(eq_bound, box).to_corner(UR, buff=0.6)

        self.play(FadeIn(eq_bound, box))
        self.wait(0.1)

        # use powers of 2 for K
        eq22 = MathTex(r"\sum_{2^m\le n<2^{m+1}}", r"\frac{1}{n^a d(nx)^b}",
                       r"\le", r"\frac{c_3}{2^{b(1+a/b-r)m}}",
                       font_size=80).set_z_index(1)

        mh.align_sub(eq22, eq22[2], eq21[2], coor_mask=UP)

        VGroup(eq22[0][1], eq22[0][9], eq22[3][3]).set_color(col_num)
        VGroup(eq22[0][2], eq22[0][7], eq22[3][-1]).set_color(col_x)
        eq22[0][8].set_color(col_op)

        shift = mh.diff(eq21[0][5], eq22[0][6])
        self.play(
            FadeOut(eq21[3][3]),
            Succession(Wait(0.3), AnimationGroup(
                       mh.rtransform(eq21[0][0], eq22[0][0],
                                     eq21[0][2:6], eq22[0][3:7],
                                     eq21[1:3], eq22[1:3],
                                     eq21[3][:3], eq22[3][:3],
                                     eq21[3][4:], eq22[3][4:-1],
                                     copy_colors=True),
                       mh.fade_replace(eq21[0][1], eq22[0][1:3]),
                       FadeOut(eq21[0][6], shift=shift),
                       FadeIn(eq22[0][7:], shift=shift),
                       run_time=1.2)),
            Succession(Wait(0.5),
                       FadeIn(eq22[3][3], eq22[3][-1]))
        )
        self.wait(0.1)

        eq23 = MathTex(r"\sum_{n=1}^\infty", r"\frac{1}{n^a d(nx)^b}",
                       r"\le", r"\sum_{m=0}^\infty",
                       r"\frac{c_3}{2^{b(1+a/b-r)m}}",
                       font_size=80).set_z_index(1)

        mh.align_sub(eq23, eq23[2], eq22[2], coor_mask=UP)

        VGroup(eq23[0][0], eq23[3][0]).set_color(col_special)
        VGroup(eq23[0][3], eq23[3][1], eq23[3][3]).set_color(col_op)
        VGroup(eq23[0][4], eq23[3][4]).set_color(col_num)
        eq23[3][2].set_color(col_x)

        self.play(
            FadeOut(eq22[0][1:4], eq22[0][5:]),
            Succession(Wait(0.3),
                       mh.rtransform(eq22[0][0], eq23[0][1],
                                     eq22[0][4], eq23[0][2],
                                     eq22[1:3], eq23[1:3],
                                     eq22[3], eq23[4],
                                     copy_colors=True, run_time=1.2)),
            Succession(Wait(0.5),
                       FadeIn(eq23[0][0], eq23[0][3:], eq23[3]))
        )
        self.wait(0.1)

        # bound geometric series
        circle = mh.circle_eq(eq23[4], color=RED).set_z_index(2).shift(DOWN*0.2)
        txt = Tex(r"\sf geometric series", font_size=55, color=RED).set_z_index(2)
        txt.next_to(circle, UP, buff=0.25)

        self.play(Create(circle), FadeIn(txt))
        self.wait(0.1)

        eq24 = MathTex(r"\sum_{n=1}^\infty", r"\frac{1}{n^a d(nx)^b}",
                       r"<", r"\infty", font_size=80).set_z_index(1)
        mh.align_sub(eq24, eq24[2], eq23[2], coor_mask=UP)

        eq24[2:].set_color(col_op)

        self.play(
            FadeOut(txt, circle, eq23[3:]),
            Succession(Wait(0.3), AnimationGroup(
                mh.rtransform(eq23[:2], eq24[:2], copy_colors=True),
                *mh.fade_replace(eq23[2], eq24[2]),
                run_time=1.2)),
            Succession(Wait(0.5), FadeIn(eq24[3]))
        )
        self.wait(0.1)

        eq_bound2 = MathTex(r"\mu<1+a/b", font_size=60).set_z_index(1)
        box2 = SurroundingRectangle(eq_bound2, color=RED, stroke_width=6, corner_radius=0.2,
                                    fill_opacity=0, buff=0.2).set_z_index(1)

        VGroup(eq_bound2, box2).move_to(box)

        eq_copy = eq_bound2[0][1].copy()
        self.play(
            FadeOut(eq_bound[0][2]),
            Succession(Wait(0.3),
                       mh.rtransform(eq_bound[0][:2], eq_bound2[0][:2],
                                     eq_bound[0][4:], eq_bound2[0][2:],
                                     eq_bound[0][3], eq_copy,
                                     copy_colors=True, run_time=1.2)),
            Succession(Wait(0.3),
                       mh.rtransform(box, box2, run_time=1.2))
        )
        self.remove(eq_copy)
        self.wait(0.1)

        # flint hills x=1/pi

        eq25 = MathTex(r"\sum_{n=1}^\infty", r"\frac{1}{n^a d(n/\pi)^b}",
                       r"<", r"\infty", font_size=80).set_z_index(1)

        mh.align_sub(eq25, eq25[2], eq24[2], coor_mask=UP)
        eq25[1][7].set_color(col_op)
        eq25[1][8].set_color(col_pi)

        self.play(mh.rtransform(eq24[0], eq25[0], eq24[1][:7], eq25[1][:7],
                                  eq24[1][8:], eq25[1][9:], eq24[2:], eq25[2:],
                                copy_colors=True),
                  mh.fade_replace(eq24[1][7], eq25[1][8]),
                  FadeIn(eq25[1][7])
                  )
        self.wait(0.1)

        eq31 = Tex(r'\sf finitely often', font_size=70, color=col_txt).set_z_index(1)
        eq32 = Tex(r'\sf if ', r'$\mu < r$', font_size=70)
        eq32[0].set_color(col_txt)
        eq32[1][::2].set_color(col_irr)
        eq32.next_to(eq31, DOWN, buff=0.4).align_to(eq31, LEFT)

        # irrationality measure of 1/pi is same as for pi
        eq26 = MathTex(r"\bigg|", r"\pi-\frac{p}{q}",
                       r"\bigg|", r"<", r"\frac{c}{q^r}",
                       font_size=80).set_z_index(1)
        eq27 = MathTex(r"\bigg|", r"\frac{q}{p}-\frac{1}{\pi}",
                       r"\bigg|", r"<", r"\frac{c}{\pi q^{r-1}p}",
                       font_size=80).set_z_index(1)
        eq28 = MathTex(r"\bigg|", r"\frac{q}{p}-\frac{1}{\pi}",
                       r"\bigg|", r"<", r"\frac{c_2}{p^r}",
                       font_size=80).set_z_index(1)

        eq26.move_to(DOWN*1.5)
        VGroup(eq31, eq32).next_to(eq26, RIGHT, buff=1.5)
        VGroup(eq31, eq26, eq32).move_to(ORIGIN, coor_mask=RIGHT)
        mh.align_sub(eq27, eq27[3], eq26[3])
        mh.align_sub(eq28, eq28[3], eq27[3])
        eq27.shift(LEFT)

        VGroup(eq26[0], eq26[1][1], eq26[1][3],
               eq26[2], eq26[3], eq26[4][1]).set_color(col_op)
        VGroup(eq26[1][2], eq26[1][4], eq26[4][2]).set_color(col_x)
        eq26[1][0].set_color(col_pi)
        eq26[4][0].set_color(col_var)
        eq26[4][3].set_color(col_irr)

        self.play(
            eq25.animate(run_time=1.5).shift(UP*1.3),
            Succession(Wait(0.5), FadeIn(eq26, eq31, eq32))
        )
        self.wait(0.1)

        # multiply through by q/(pi*p)
        VGroup(eq27[1][5], eq27[4][5]).set_color(col_op)
        VGroup(eq27[1][4], eq27[4][6]).set_color(col_num)

        self.play(
            mh.rtransform(eq26[0], eq27[0],
                          eq26[1][4], eq27[1][0],
                          eq26[1][3], eq27[1][1],
                          eq26[1][2], eq27[1][2],
                          eq26[1][1], eq27[1][3],
                          eq26[1][0], eq27[1][6],
                          eq26[2:4], eq27[2:4],
                          eq26[4][:2], eq27[4][:2],
                          eq26[1][0].copy(), eq27[4][2],
                          eq26[4][2:], eq27[4][3:5],
                          eq26[1][2].copy(), eq27[4][7],
                          copy_colors=True),
            FadeIn(eq27[1][4:6],
                   shift=mh.diff(eq26[1][0], eq27[1][6])),
            FadeIn(eq27[4][5:7],
                   shift=mh.diff(eq26[4][3], eq27[4][4])),
            run_time=1.5
        )
        self.wait(0.1)

        # absorb constants using p comparable to q
        eq28[4][1].set_color(col_num)

        eq_copy = eq28[4][3].copy().set_color(col_x)
        self.play(
            FadeOut(eq27[4][2], eq27[4][5:7]),
            Succession(Wait(0.3), AnimationGroup(
                mh.rtransform(eq27[:4], eq28[:4],
                              eq27[4][0], eq28[4][0],
                              eq27[4][1], eq28[4][2],
                              eq27[4][7], eq28[4][3],
                              eq27[4][4], eq28[4][4],
                              copy_colors=True),
                *mh.fade_replace(eq27[4][3], eq_copy),
                run_time=1.2)),
            Succession(Wait(0.5), FadeIn(eq28[4][1]))
        )
        self.remove(eq_copy)
        self.wait(0.1)

        # set a=3, b=2
        eq29 = MathTex(r"\sum_{n=1}^\infty", r"\frac{1}{n^3 d(n/\pi)^2}",
                       r"<", r"\infty", font_size=80).set_z_index(1)
        mh.align_sub(eq29, eq29[2], eq25[2])

        eq_bound3 = MathTex(r"\mu<1+3/2", font_size=60).set_z_index(1)
        box3 = SurroundingRectangle(eq_bound3, color=RED, stroke_width=6,
                                    corner_radius=0.2, fill_opacity=0,
                                    buff=0.2).set_z_index(1)
        VGroup(eq_bound3, box3).move_to(box2)

        VGroup(eq29[1][3], eq29[1][-1],
               eq_bound3[0][4], eq_bound3[0][6]).set_color(col_num)

        self.play(
            mh.rtransform(eq25[0], eq29[0],
                          eq25[1][:3], eq29[1][:3],
                          eq25[1][4:-1], eq29[1][4:-1],
                          eq25[2:], eq29[2:],
                          eq_bound2[0][:4], eq_bound3[0][:4],
                          eq_bound2[0][5], eq_bound3[0][5],
                          copy_colors=True),
            mh.rtransform(box2, box3),
            mh.fade_replace(eq25[1][3], eq29[1][3]),
            mh.fade_replace(eq25[1][-1], eq29[1][-1]),
            mh.fade_replace(eq_bound2[0][4], eq_bound3[0][4]),
            mh.fade_replace(eq_bound2[0][6], eq_bound3[0][6])
        )
        self.wait(0.1)

        eq30 = MathTex(r"\sum_{n=1}^\infty", r"\frac{1}{n^3\sin^2 n}",
                       r"<", r"\infty", font_size=80).set_z_index(1)

        eq30[1][4:7].set_color(col_trig)

        eq_bound4 = MathTex(r"\mu<5/2", font_size=60).set_z_index(1)
        box4 = SurroundingRectangle(eq_bound4, color=RED, stroke_width=6,
                                    corner_radius=0.2, fill_opacity=0,
                                    buff=0.2).set_z_index(1)
        VGroup(eq_bound4, box4).move_to(box3)
        eq_bound4[0][2].set_color(col_num)

        self.play(
            FadeOut(eq28, eq29[1][4:6], eq29[1][7:10], eq_bound3[0][2:4], eq31, eq32),
            Succession(Wait(0.3), AnimationGroup(
                mh.rtransform(eq29[0], eq30[0],
                              eq29[1][:4], eq30[1][:4],
                              eq29[1][6], eq30[1][8],
                              eq29[1][-1], eq30[1][7],
                              eq29[2:], eq30[2:],
                              eq_bound3[0][:2], eq_bound4[0][:2],
                              eq_bound3[0][5:], eq_bound4[0][3:],
                              copy_colors=True),
                mh.rtransform(box3, box4),
                mh.fade_replace(eq_bound3[0][4], eq_bound4[0][2]),
                FadeIn(eq30[1][4:7], shift=mh.diff(eq29[1][6], eq30[1][8])+LEFT*0.5),
                run_time=1.2))
        )
        self.wait(6)

class ConvergenceSine(ConvergenceFH):
    def construct(self):
        MathTex.set_default(font_size=100, stroke_width=1.5)

        eq1 = MathTex(r'\lvert\sin n\rvert', r'\sim', r'd(n/\pi)')
        VGroup(eq1[0][0], eq1[0][-1], eq1[2][0], eq1[2][3]).set_color(col_op)
        eq1[0][1:4].set_color(col_trig)
        VGroup(eq1[0][-2], eq1[2][2]).set_color(col_x)
        eq1[2][-2].set_color(col_pi)
        eq1_1 = eq1[0].copy().move_to(ORIGIN, coor_mask=RIGHT)

        self.add(eq1_1)
        self.play(
            mh.rtransform(eq1_1, eq1[0], run_time=1.5),
            Succession(Wait(0.7), FadeIn(eq1[1:]))
        )
        self.wait()

class ConvergencedSep(ConvergenceFH):
    def construct(self):
        MathTex.set_default(font_size=80, stroke_width=1.5)

        eq1 = Tex(r'$d(nx)$', r'{\sf\ are\ separated\ by\ }', r'$\sim1/K$', r'?')
        eq1[1].set_color(col_txt)
        VGroup(eq1[0][0], eq1[2][2]).set_color(col_op)
        VGroup(eq1[0][2], eq1[2][3]).set_color(col_x)
        eq1[0][-2].set_color(col_p)
        eq1[2][1].set_color(col_num)
        eq1[-1][-1].set_color(RED)

        self.add(eq1)

class ConvergenceFI(ConvergenceFH):
    bgcolor = GREY
    def construct(self):
        MathTex.set_default(font_size=80, stroke_width=1.5)
        txt1 = Tex(r'{\bf\sf Fundamental Inequality}', r' $\lvert n\rvert\ge1$', r'\sf\ for any nonzero integer ',
                   r'$n$', font_size=70).set_z_index(2)
        txt1[1:].next_to(txt1[0], DOWN, buff=0.3)
        txt1[0].set_color(col_txt).set_stroke(width=3)

        VGroup(txt1[-1], txt1[1][1]).set_color(col_x)
        VGroup(txt1[1][-1]).set_color(col_num)
        VGroup(txt1[2], txt1[1][3]).set_color(WHITE*0.8)
        txt1[1][:3:2].set_color(col_op)
        box1 = SurroundingRectangle(txt1, stroke_width=8, stroke_opacity=1, fill_opacity=0.6, stroke_color=RED,
                                    fill_color=BLACK, buff=0.4, corner_radius=0.2).set_z_index(1)
        VGroup(box1, txt1).move_to(ORIGIN).to_edge(DOWN, buff=0.6)
        self.add(box1, txt1)


class SqrtTwo(ConvergenceFH):
    bgcolor = GREY
    def construct(self):
        eq1 = MathTex(r'\sqrt{2}', font_size=240, stroke_width=4)
        eq1[0][:-1].set_color(col_op)
        eq1[0][-1].set_color(col_num)
        eq1.height = 2.4
        eq1.move_to(DOWN * config.frame_height / 4)
        eq1 = mh.eq_shadow(eq1, bg_stroke_width=14)
        target = eq1.get_center()
        eq1.shift(RIGHT * (config.frame_x_radius + eq1.width / 2 + 0.2))
        self.add(eq1)
        self.play(eq1.animate.move_to(target + LEFT * 0.38),
                  rate_func=mh.rate_func_quad(0.1, 0.45), run_time=0.6)
        self.play(eq1.animate.move_to(target), run_time=0.27)
        self.wait(1)

        # Rational approximation
        frac = r'\frac{p}{q}'
        root = r'\sqrt{2}'

        def colour_terms(fraction, op, radical):
            fraction[0].set_color(col_x)
            fraction[1].set_color(col_op)
            fraction[2].set_color(col_x)
            op.set_color(WHITE)
            radical[:-1].set_color(col_op)
            radical[-1].set_color(col_num)

        eq2 = MathTex(frac, r'\approx', root, font_size=120, stroke_width=2)
        eq3 = MathTex(root, '-', frac, font_size=120, stroke_width=2)
        colour_terms(*eq2)
        colour_terms(eq3[2], eq3[1], eq3[0])
        for eq in (eq2, eq3):
            eq.move_to(target)

        eq2 = mh.eq_shadow(eq2, bg_stroke_width=10)
        eq3 = mh.eq_shadow(eq3, bg_stroke_width=10)
        self.play(
            mh.rtransform(eq1[0], eq2[2], run_time=1.2),
            Succession(Wait(0.4), FadeIn(eq2[:2], run_time=0.8))
        )
        self.wait(0.1)

        # Exchange the terms, passing the radical above the fraction.
        def swap_term(source, dest, height):
            start = source.copy()

            def move_term(mob, alpha):
                bend = 4 * alpha * (1 - alpha)
                centre = interpolate(start.get_center(), dest.get_center(), alpha)
                mob.become(start).scale(1 - 0.26 * bend)
                mob.move_to(centre + UP * height * bend)

            return UpdateFromAlphaFunc(source, move_term, run_time=1.2)

        self.play(
            swap_term(eq2[0], eq3[2], -0.46),
            swap_term(eq2[2], eq3[0], 0.78),
            Transform(eq2[1], eq3[1], run_time=1.2)
        )
        self.remove(*eq2)
        self.add(eq3)
        self.wait(0.1)

        # Multiply by the conjugate
        product = (r'\bigg(', root, '+', frac, r'\bigg)',
                   r'\bigg|\,', root, '-', frac, r'\,\bigg|')

        def style_product(eq):
            colour_terms(eq[3], eq[2], eq[1])
            colour_terms(eq[8], eq[7], eq[6])
            VGroup(eq[5], eq[9]).set_color(col_op)
            eq.set_z_index(4).move_to(target)
            return SurroundingRectangle(eq, corner_radius=0.2, buff=0.3,
                                        fill_color=BLACK, fill_opacity=0.6,
                                        stroke_width=0).set_z_index(0)

        eq4 = MathTex(*product, font_size=96, stroke_width=1.5)
        box1 = style_product(eq4)

        # Move each outline with its glyph as it fades into the box.
        rhs = mh.eq_shadow(eq4[6:9].copy(), bg_stroke_width=10)
        for part in rhs:
            for glyph in part:
                glyph[1].set_opacity(0)

        self.play(
            FadeIn(box1, run_time=1),
            ReplacementTransform(eq3, rhs, run_time=1.5),
            Succession(Wait(0.5), FadeIn(eq4[:5], eq4[5], eq4[9]))
        )
        self.remove(rhs, *eq4)
        self.add(eq4)
        self.wait(0.1)

        # Difference of squares
        eq5 = MathTex(*product, '=', r'\bigg|\,', '2', '-',
                      r'\frac{p^2}{q^2}', r'\,\bigg|', font_size=80, stroke_width=1.5)
        eq5.scale_to_fit_width(config.frame_width - 2.6)
        box2 = style_product(eq5)
        VGroup(eq5[11], eq5[14][2], eq5[15]).set_color(col_op)
        sq = eq5[14]
        VGroup(sq[0], sq[3]).set_color(col_x)
        VGroup(sq[1], sq[4], eq5[12]).set_color(col_num)

        # Merge the two copies of each term, leaving the product intact.
        flying = VGroup()
        destinations = VGroup()
        for i, j in ((3, 1), (8, 6)):
            flying.add(eq4[i].copy(), eq4[j][-1].copy())
            destinations.add(VGroup(sq[0], sq[2], sq[3]).copy(), eq5[12][-1].copy())
        flying.add(eq4[7].copy())
        destinations.add(eq5[13].copy())
        flying.set_z_index(6)
        destinations.set_z_index(6)

        self.play(
            mh.rtransform(box1, box2, eq4, eq5[:10], run_time=1.2),
            Succession(Wait(0.3), Transform(flying, destinations, run_time=1.2)),
            *[Succession(Wait(0.3), FadeOut(eq4[i][:-1].copy().set_z_index(6),
                         shift=mh.diff(eq4[i][-1], eq5[12]), run_time=1.2))
              for i in (1, 6)],
            Succession(Wait(0.7), FadeIn(eq5[10:12], eq5[15], run_time=0.8)),
            Succession(Wait(1.1), FadeIn(sq[1], sq[4], run_time=0.4))
        )
        self.remove(flying, *eq5)
        self.add(eq5)
        self.wait(0.1)

        # Put the difference over a common denominator
        eq6 = MathTex(*product, '=', r'\frac{|2q^2-p^2|}{q^2}',
                      font_size=eq5.font_size, stroke_width=1.5)
        box3 = style_product(eq6)
        VGroup(eq6, box3).shift(mh.diff(eq6[10], eq5[10]))
        diff = eq6[11]
        VGroup(diff[0], diff[7], diff[8]).set_color(col_op)
        VGroup(diff[2], diff[5], diff[9]).set_color(col_x)
        VGroup(diff[1], diff[3], diff[6], diff[10]).set_color(col_num)

        self.play(
            mh.rtransform(box2, box3, eq5[:11], eq6[:11],
                          sq[:2], diff[5:7],
                          eq5[12], diff[1], eq5[13], diff[4],
                          sq[2], diff[8],
                          sq[3:], diff[9:]),
            mh.stretch_replace(eq5[11], diff[0], eq5[15], diff[7]),
            ReplacementTransform(sq[3:].copy(), diff[2:4], path_arc=-PI/2),
            run_time=1.5
        )
        self.wait(0.1)

        # The numerator is the absolute value of a nonzero integer.
        numerator = diff[:8]
        circle = mh.circle_eq(numerator, color=RED, scale=0.55)
        circle.stretch(1.16, 0).stretch(1.09, 1).shift(UP * 0.04).set_z_index(6)
        self.play(Create(circle, rate_func=linear, run_time=0.6))
        self.wait(0.1)

        eq7 = MathTex(*product, r'\ge', r'\frac{1}{q^2}',
                      font_size=eq6.font_size, stroke_width=1.5)
        box4 = style_product(eq7)
        eq7[11][1].set_color(col_op)
        eq7[11][2].set_color(col_x)
        VGroup(eq7[11][0], eq7[11][3]).set_color(col_num)

        one = eq7[11][0].copy().move_to(numerator)
        ge = eq7[10].copy().move_to(eq6[10])
        self.play(
            FadeOut(numerator, eq6[10]),
            Succession(Wait(0.3), FadeIn(one, ge, run_time=0.7))
        )
        self.wait(0.1)

        # Re-centre and shorten the fraction bar.
        self.play(
            FadeOut(circle, shift=mh.diff(one, eq7[11][0]), run_time=1.2),
            mh.rtransform(box3, box4, eq6[:10], eq7[:10],
                          ge, eq7[10], one, eq7[11][0],
                          diff[8:], eq7[11][1:], run_time=1.2)
        )
        self.wait(0.1)

        bound_circle = mh.circle_eq(eq7[11], color=RED, scale=0.75)
        bound_circle.set_z_index(6)
        bound_label = Tex(r"\sf arithmetic lower bound", font_size=55,
                          stroke_width=1.5, color=RED)
        bound_label = mh.eq_shadow(bound_label)
        bound_label.next_to(bound_circle, UP, buff=0.15)
        self.play(Create(bound_circle, rate_func=linear, run_time=0.6),
                  FadeIn(bound_label))
        self.wait(0.6)
        self.play(FadeOut(bound_circle, bound_label), run_time=0.5)
        self.wait(0.1)

        # For close approximations, p/q < 2.
        two = MathTex('2', font_size=eq7.font_size, stroke_width=1.5,
                      color=col_num).set_z_index(4)
        two.move_to(eq7[3][1]).move_to(eq7[1][-1], coor_mask=UP)
        self.play(FadeOut(eq7[3]), FadeIn(two))
        self.wait(0.1)

        # Divide by sqrt(2) + 2.
        eq8 = MathTex(*product[5:], r'\ge', r'\frac{1}{(\sqrt{2}+2)q^2}',
                      font_size=eq7.font_size, stroke_width=1.5).set_z_index(4)
        eq9 = MathTex(*product[5:], r'\ge', r'\frac{c}{q^2}',
                      font_size=eq7.font_size, stroke_width=1.5).set_z_index(4)
        boxes = []
        for eq in (eq8, eq9):
            eq.move_to(target)
            VGroup(eq[0], eq[4], eq[6][1]).set_color(col_op)
            colour_terms(eq[3], eq[2], eq[1])
            eq[6][-2].set_color(col_x)
            eq[6][-1].set_color(col_num)
            boxes.append(SurroundingRectangle(eq, corner_radius=0.2, buff=0.3,
                                              fill_color=BLACK, fill_opacity=0.6,
                                              stroke_width=0).set_z_index(0))
        box5, box6 = boxes
        f = eq8[6]
        f[3:5].set_color(col_op)
        VGroup(f[0], f[5], f[7]).set_color(col_num)
        eq9[6][0].set_color(col_var)

        # Divide in one continuous sweep.
        arc = 1.05
        start_box = box4.copy()

        def resize_box(mob, alpha):
            extra = 4 * alpha * (1 - alpha)
            mob.interpolate(start_box, box5, alpha)
            mob.stretch_to_fit_height(mob.height + 1.1 * extra)
            mob.shift(DOWN * 0.19 * extra)

        self.play(
            UpdateFromAlphaFunc(box4, resize_box),
            mh.rtransform(eq7[5:11], eq8[:6], path_arc=0.95),
            mh.rtransform(eq7[11][:2], f[:2], eq7[11][2:], f[-2:]),
            mh.rtransform(eq7[1], f[3:6], eq7[2][0], f[6],
                          two[0][0], f[7], path_arc=arc),
            mh.stretch_replace(eq7[0], f[2], eq7[4], f[8], path_arc=arc),
            run_time=1.5
        )
        self.remove(box4)
        self.add(box5)
        self.wait(0.1)

        # Absorb the constant into c.
        self.play(
            FadeOut(f[2:9]),
            Succession(Wait(0.3),
                       mh.rtransform(box5, box6, eq8[:6], eq9[:6],
                                     f[1], eq9[6][1], f[-2:], eq9[6][2:],
                                     run_time=1.2)),
            *mh.fade_replace(f[0], eq9[6][0], run_time=1.5)
        )
        self.wait(1)


class AlgebraicMeasures(ConvergenceFH):
    def construct(self):
        font_size = 90
        eq1 = MathTex(r'\mu', r'\big(', r'\sqrt{2}', r'\,\big)', '=', '2',
                      font_size=font_size, stroke_width=1.5)
        eq2 = MathTex(r'\mu', r'\big(', r'\sqrt[3]{2}', r'\,\big)', '=', '{}?',
                      font_size=font_size, stroke_width=1.5)

        for eq in (eq1, eq2):
            eq[0].set_color(col_irr)
            eq[2][:-1].set_color(col_op)
            eq[2][-1].set_color(col_num)
        eq1[5].set_color(col_num)
        eq2[2][0].set_color(col_num)
        eq2[5].set_color(RED)

        eq1.to_edge(DOWN, buff=1.4)
        mh.align_sub(eq2, eq2[4], eq1[4], coor_mask=UP)

        eq1 = mh.eq_shadow(eq1, bg_stroke_width=7)
        eq2 = mh.eq_shadow(eq2, bg_stroke_width=7)

        self.add(eq1)
        self.play(
            mh.rtransform(eq1[:2], eq2[:2], eq1[2], eq2[2][1:],
                          eq1[3:5], eq2[3:5]),
            *mh.fade_replace(eq1[5], eq2[5]),
            FadeIn(eq2[2][0], shift=mh.diff(eq1[2][0], eq2[2][1])),
            run_time=1.2
        )
        self.wait(0.1)

        eq3 = MathTex(r'\mu', '(', 'a', ')', '=', '{}?',
                      font_size=font_size, stroke_width=1.5)
        eq3[0].set_color(col_irr)
        eq3[2].set_color(col_p)
        eq3[5].set_color(RED)
        mh.align_sub(eq3, eq3[4], eq2[4], coor_mask=UP)

        polynomial = MathTex(r'c_0', '+', r'c_1a', '+', r'\cdots', '+',
                             r'c_{d-1}a^{d-1}', '+', r'c_da^d', '=', '0',
                             font_size=70, stroke_width=1.5).set_z_index(4)
        VGroup(polynomial[0][0], polynomial[2][0],
               polynomial[6][0], polynomial[8][0]).set_color(col_var)
        VGroup(polynomial[2][2], polynomial[6][4], polynomial[8][2]).set_color(col_p)
        VGroup(polynomial[0][1], polynomial[2][1], polynomial[6][3],
               polynomial[6][7], polynomial[10]).set_color(col_num)
        VGroup(polynomial[6][1], polynomial[6][5],
               polynomial[8][1], polynomial[8][3]).set_color(col_irr)

        box = SurroundingRectangle(polynomial, corner_radius=0.2, buff=0.24,
                                   fill_color=BLACK, fill_opacity=0.6,
                                   stroke_width=0).set_z_index(0)
        panel = VGroup(box, polynomial).to_edge(DOWN, buff=0.6)
        lift = UP * max(0, box.get_top()[1] + 0.3 - eq3.get_bottom()[1])
        eq3 = mh.eq_shadow(eq3, bg_stroke_width=7)

        self.play(
            mh.rtransform(eq2[:2], eq3[:2], eq2[3:], eq3[3:]),
            mh.fade_replace(eq2[2], eq3[2], coor_mask=RIGHT),
            run_time=1.2
        )
        self.remove(*eq3)
        self.add(eq3)
        self.wait(0.1)
        self.play(eq3.animate.shift(lift), FadeIn(panel))
        self.wait(0.1)

        eq4 = MathTex(r'\mu', '(', 'a', ')', r'\le', 'd',
                      font_size=font_size, stroke_width=1.5)
        VGroup(eq4[0], eq4[5]).set_color(col_irr)
        eq4[2].set_color(col_p)
        mh.align_sub(eq4, eq4[4], eq3[4], coor_mask=UP)
        eq4 = mh.eq_shadow(eq4, bg_stroke_width=7)

        degree = polynomial[8][3]
        degree_copy = mh.eq_shadow(VGroup(VGroup(degree.copy())),
                                   bg_stroke_width=0)[0]
        self.play(
            FadeOut(eq3[:5]), FadeIn(eq4[:5]),
            FadeOut(eq3[5]),
            ReplacementTransform(degree_copy, eq4[5], path_arc=PI / 6),
            run_time=1.2
        )
        self.wait(0.1)

        eq5 = MathTex(r'\mu', '(', 'a', ')', '=', '2',
                      font_size=font_size, stroke_width=1.5)
        eq5[0].set_color(col_irr)
        eq5[2].set_color(col_p)
        eq5[5].set_color(col_num)
        mh.align_sub(eq5, eq5[0], eq4[0][0][0])
        eq5_1 = MathTex(r'<', r'{}-{}', font_size=font_size, stroke_width=1.5)
        eq5_1[0].move_to(eq4[4], aligned_edge=UR)
        eq5_1[1].move_to(eq4[4], aligned_edge=DR)
        eq5_1 = mh.eq_shadow(eq5_1, bg_stroke_width=7)
        eq5_2 = MathTex(r'{}-{}', font_size=font_size, stroke_width=1.5)
        eq5_2[0].move_to(eq5[4], aligned_edge=UR)
        eq5_2 = mh.eq_shadow(eq5_2, bg_stroke_width=7)
        eq5 = mh.eq_shadow(eq5, bg_stroke_width=7)

        self.remove(eq4[4])
        self.add(eq5_1)


        self.play(
            mh.rtransform(eq4[:4], eq5[:4]),
            # mh.fade_replace(eq5_1, eq5[4]),
            eq5_1[1].animate.move_to(eq5[4], aligned_edge=DR),
            mh.fade_replace(eq5_1[0], eq5_2[0]),
            mh.fade_replace(eq4[5], eq5[5]),
        )
        self.wait(1)

class Roth(ConvergenceFH):
    def construct(self):
        MathTex.set_default(font_size=70, stroke_width=1.5)
        txt1 = Tex(r'\sf Thue\,-Siegel-Roth', stroke_width=2.5, color=col_txt)
        txt2 = Tex(r'\sf Every irrational algebraic number',
                   r'has irrationality measure $2$', color=WHITE*0.8)
        txt2[1].next_to(txt2[0], DOWN, buff=0.2).align_to(txt2[0], LEFT)
        txt2.next_to(txt1, DOWN, buff=0.3)
        txt2[1][-1].set_color(col_num)
        rect = SurroundingRectangle(VGroup(txt1, txt2).set_z_index(1), fill_color=BLACK, fill_opacity=0.6, stroke_color=RED,
                                    stroke_width=8, buff=0.3, corner_radius=0.2)
        gp = VGroup(txt1, txt2, rect)
        gp.move_to(ORIGIN).to_edge(DOWN, buff=0.4)
        self.add(gp)

col_m = ORANGE*0.3+WHITE*0.5

def roth_polynomial():
    def row(*parts):
        return MathTex(*parts, font_size=68, stroke_width=1.5).set_z_index(4)

    head = row('f(', 'x_1', ',', 'x_2', ',', 'x_3', ',', r'\ldots', ',', 'x_m', ')', '=', 'c_0', '+{}')
    linear_terms = row('c_1', 'x_1', '+', 'c_2', 'x_2', '+', r'\cdots', '+', 'c_m', 'x_m', '+{}')
    quadratic = row('c_{11}', 'x_1^2', '+', 'c_{12}', 'x_1', 'x_2', '+',
                    'c_{22}', 'x_2^2', '+', 'c_{33}', 'x_3^2', '+', r'\cdots')
    head[0][0].set_color(col_psi)
    for line in (head, linear_terms, quadratic):
        for part in line:
            if part.tex_string.startswith(('c', 'x')):
                part[0].set_color(col_var if part.tex_string.startswith('c') else col_x)
                part[1:].set_color(col_m if 'm' in part.tex_string else col_num)

    eq2 = VGroup(head, linear_terms, quadratic).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
    eq2[1:].shift(RIGHT * 0.8)
    if eq2.width > config.frame_width - 1:
        eq2.scale_to_fit_width(config.frame_width - 1)
    return eq2.center()


class RothProof(ConvergenceFH):
    def construct(self):
        eq1 = MathTex('f(x)', '=', 'c_0', '+', 'c_1x', '+', 'c_2x^2', '+', r'\cdots',
                      font_size=80, stroke_width=1.5).set_z_index(4)
        eq1[0][0].set_color(col_psi)
        VGroup(eq1[0][2], eq1[4][2], eq1[6][2]).set_color(col_x)
        VGroup(eq1[2][0], eq1[4][0], eq1[6][0]).set_color(col_var)
        VGroup(eq1[2][1], eq1[4][1], eq1[6][1], eq1[6][3]).set_color(col_num)

        box1 = SurroundingRectangle(eq1, corner_radius=0.2, buff=0.24,
                                    fill_color=BLACK, fill_opacity=0.6, stroke_width=0)
        panel = VGroup(box1, eq1).to_edge(DOWN, buff=0.6)
        self.add(panel)

        head, linear_terms, quadratic = roth_polynomial()

        self.remove(panel)
        self.add(box1, eq1)
        x = eq1[0][2]
        self.play(
            FadeOut(box1, run_time=1),
            mh.rtransform(eq1[0][:2], head[0], x, head[1][0],
                          x.copy(), head[3][0], x.copy(), head[5][0], x.copy(), head[9][0],
                          eq1[0][3], head[10], eq1[1:4], head[11:],
                          eq1[4][:2], linear_terms[0], eq1[4][2], linear_terms[1][0],
                          eq1[5], quadratic[6], eq1[6][:2], quadratic[7][:2],
                          eq1[6][2:], quadratic[8][:2], eq1[7:], quadratic[12:], run_time=1.5),
            Succession(Wait(0.6), FadeIn(head[2:10:2], head[7],
                                         *[head[i][1:] for i in (1, 3, 5, 9)],
                                         linear_terms[1][1:], linear_terms[2:], quadratic[:6],
                                         quadratic[7][2:], quadratic[8][2:], quadratic[9:12],
                                         run_time=0.9))
        )
        self.wait(1)


class RothProof2(ConvergenceFH):
    bgcolor = BLACK

    def construct(self):
        eq1 = roth_polynomial()
        self.wait(0.1)
        self.add(eq1)
        self.wait(0.1)

        lhs = eq1[0][:12].copy()
        eq2 = MathTex('f(', 'a', ',', 'a', ',', 'a', ',', r'\ldots', ',', 'a', ')', '=', '0',
                      font_size=eq1[0].font_size, stroke_width=1.5).set_z_index(4)
        eq2[0][0].set_color(col_psi)
        eq2[-1].set_color(col_num)
        eq2.next_to(eq1[0], UP, buff=0.55)
        eq2.shift(RIGHT * (lhs[11].get_x() - eq2[11].get_x()))
        arguments = (1, 3, 5, 9)
        for i in range(11):
            eq2[i].set_x(lhs[i].get_x())
        VGroup(*(eq2[i] for i in arguments)).set_color(col_p)

        self.play(
            mh.rtransform(lhs[0:7:2], eq2[0:7:2], lhs[7:9], eq2[7:9], lhs[10:], eq2[10:12]),
            *[anim for i in arguments for anim in mh.fade_replace(lhs[i], eq2[i])],
            FadeIn(eq2[-1], shift=mh.diff(lhs[11], eq2[11])),
            run_time=1.2
        )
        self.wait(0.1)

        eq3 = MathTex('f', '=', 'x_1', '-', 'x_2', font_size=eq1[0].font_size,
                      stroke_width=1.5).set_z_index(4)
        eq3[0].set_color(col_psi)
        for term in (eq3[2], eq3[4]):
            term[0].set_color(col_x)
            term[1].set_color(col_num)
        eq3.next_to(eq1, DOWN, buff=0.6)
        slash = Line(eq3.get_corner(DL) + 0.1 * UL, eq3.get_corner(UR) + 0.1 * RIGHT,
                     color=RED, stroke_width=8).set_z_index(5)

        self.play(FadeIn(eq3))
        self.wait(0.1)
        self.play(Create(slash, rate_func=linear), run_time=0.5)
        self.wait(0.1)
        self.play(FadeOut(eq3, slash))
        self.wait(0.1)

        coefficients = [part for row in eq1 for part in row if part.tex_string.startswith('c_')]
        circles = VGroup()
        for coeff in coefficients:
            circle = mh.circle_eq(coeff, color=RED, scale=0.45)
            circle.stretch_to_fit_width(coeff.width + 0.17).stretch_to_fit_height(coeff.height + 0.24)
            circles.add(circle.move_to(coeff).set_z_index(6))

        def stagger(animations, delay=0.3):
            self.play(*(Succession(Wait(i * delay), anim) if i else anim
                        for i, anim in enumerate(animations)))

        stagger(Create(circle, rate_func=linear, run_time=0.4) for circle in circles)
        self.wait(0.1)

        # Vanishing conditions at (a, ..., a).
        def condition(tex, f_index, x_indices=(), num_indices=()):
            eq = MathTex(tex, '=', '0', font_size=56, stroke_width=1.5).set_z_index(4)
            eq[0].set_color(col_op)
            eq[0][f_index].set_color(col_psi)
            eq[2].set_color(col_num)
            for i in x_indices:
                eq[0][i].set_color(col_x)
            for i in num_indices:
                eq[0][i].set_color(col_num)
            return eq

        conditions = VGroup(condition('f', 0))
        for index in ('1', '2', 'm'):
            eq = condition(r'\frac{\partial f}{\partial x_' + index + '}', 1, (4,))
            eq[0][5].set_color(col_m if index == 'm' else col_num)
            conditions.add(eq)
        conditions.add(
            condition(r'\frac{\partial^2 f}{\partial x_1^2}', 2, (5,), (1, 6, 7)),
            condition(r'\frac{\partial^2 f}{\partial x_1\partial x_2}', 2, (5, 8), (1, 6, 9))
        )
        top, bottom = conditions[:4], conditions[4:]
        for row in (top, bottom):
            row.arrange(RIGHT, buff=0.85)
            for eq in row[1:]:
                mh.align_sub(eq, eq[1], row[0][1], coor_mask=UP)
        bottom.next_to(top, DOWN, buff=0.42)
        expansion = VGroup(eq1, circles)
        lift = UP * (eq2.get_top()[1] - eq1.get_top()[1])
        space = expansion.get_bottom()[1] + lift[1] + config.frame_y_radius - 0.35
        # conditions.scale(min(1, (config.frame_width - 1) / conditions.width,
        #                      (space - 0.45) / conditions.height))
        conditions.to_edge(DOWN, buff=0.35).set_x(0)
        zero = conditions[0]
        self.play(expansion.animate.shift(lift),
                  eq2.animate.shift(UP * (zero[1].get_y() - eq2[11].get_y())),
                  run_time=1.2)
        self.wait(0.1)
        self.play(
            FadeOut(eq2[0][1], eq2[1:11], scale=0.15, target_position=zero[0], run_time=0.8),
            mh.rtransform(eq2[0][0], zero[0][0], eq2[11:], zero[1:], run_time=1.2)
        )
        stagger(FadeIn(eq, rate_func=linear, run_time=0.5) for eq in conditions[1:])
        etc = Tex(r'\sf etc.', font_size=60, stroke_width=1.5, color=col_txt)
        etc.next_to(conditions[-1], RIGHT, buff=0.6)
        self.play(FadeIn(etc, rate_func=linear), run_time=0.5)
        self.wait(0.1)
        self.play(FadeOut(conditions, etc, circles))
        self.wait(0.1)

        indices = ('1', '2', 'm')

        def approximation_row(labelled=False):
            row = VGroup()
            for index in indices:
                if index == 'm':
                    row.add(MathTex(r'\ldots,', font_size=76, stroke_width=1.5))
                prefix = (f'r_{index}', '=') if labelled else ()
                frac = rf'\frac{{p_{index}}}{{q_{index}}}'
                eq = MathTex(*prefix, frac, r'\approx', 'a' if index == 'm' else 'a,',
                             font_size=76, stroke_width=1.5)
                sub_colour = col_m if index == 'm' else col_num
                if labelled:
                    eq[0][0].set_color(col_x)
                    eq[0][1].set_color(sub_colour)
                fraction = eq[-3]
                VGroup(fraction[0], fraction[3]).set_color(col_x)
                VGroup(fraction[1], fraction[4]).set_color(sub_colour)
                fraction[2].set_color(col_op)
                eq[-1][0].set_color(col_p)
                row.add(eq)

            row.arrange(RIGHT, buff=0.42)
            mh.align_sub(row[2], row[2][0][-1], row[1][-1][-1], coor_mask=UP)
            if row.width > config.frame_width - 0.9:
                row.scale_to_fit_width(config.frame_width - 0.9)
            return row.set_y((eq1.get_bottom()[1] - config.frame_y_radius) / 2)

        approximations = approximation_row()
        stagger(FadeIn(eq, rate_func=linear, run_time=0.5) for eq in approximations)
        self.wait(0.1)

        labelled = approximation_row(labelled=True)
        positions = (0, 1, 3)
        self.play(
            *[mh.rtransform(approximations[i], labelled[i][2:]) for i in positions],
            mh.rtransform(approximations[2], labelled[2]),
            Succession(Wait(0.4), FadeIn(*(labelled[i][:2] for i in positions), run_time=0.8)),
            run_time=1.2
        )
        self.wait(0.1)

        head = eq1[0]
        moving_args = (1, 3, 9)
        moves = []
        for i, j, index in zip(positions, moving_args, indices):
            target = MathTex(f'r_{index}', font_size=head.font_size, stroke_width=1.5)[0]
            mh.copy_colors_eq(labelled[i][0], target)
            target.move_to(head[j]).align_to(head[j], DOWN).set_z_index(6)
            moves.append(ReplacementTransform(labelled[i][0].copy().set_z_index(6), target))
        r3 = MathTex('r_3', font_size=head.font_size, stroke_width=1.5)[0]
        mh.copy_colors_eq(head[5], r3)
        r3.move_to(head[5]).align_to(head[5], DOWN).set_z_index(6)
        self.play(
            *moves,
            *mh.fade_replace(head[5], r3),
            Succession(Wait(0.7), FadeOut(*(head[j] for j in moving_args), run_time=0.5)),
            run_time=1.2
        )
        self.wait(0.1)

        # Taylor expansion at (a, ..., a).
        values = {j: move.target_mobject for j, move in zip(moving_args, moves)}
        values[5] = r3
        lhs_r = VGroup(*(values.get(j, head[j]) for j in range(11)))

        def taylor_row(*parts):
            line = MathTex(*parts, font_size=60, stroke_width=1.5).set_z_index(4)
            for part in line:
                tex = part.tex_string
                if tex.startswith('f'):
                    part[0].set_color(col_psi)
                    if len(part) > 1:
                        part[2:].set_color(col_num)
                elif tex.startswith('r_'):
                    part[0].set_color(col_x)
                    part[1].set_color(col_num)
                elif tex == 'a':
                    part.set_color(col_p)
                elif tex == ')^2':
                    part[-1].set_color(col_num)
                elif tex == r'\tfrac12':
                    part.set_color(col_num)
                    part[1].set_color(col_op)
            return line

        constant = taylor_row('f', '(', 'a', ',', 'a', ',', r'\ldots', ',', 'a', ')', '+{}')
        first = taylor_row('f_{,1}', '(', 'r_1', '-', 'a', ')', '+',
                           'f_{,2}', '(', 'r_2', '-', 'a', ')', '+', r'\cdots', '+{}')
        second = taylor_row(r'\tfrac12', 'f_{,11}', '(', 'r_1', '-', 'a', ')^2', '+',
                            r'\tfrac12', 'f_{,22}', '(', 'r_2', '-', 'a', ')^2',
                            '+', r'\cdots', '+', r'\cdots')
        constant.align_to(head[12], LEFT)
        mh.align_sub(constant, constant[0], head[0][0], coor_mask=UP)
        for line, old in ((first, eq1[1]), (second, eq1[2])):
            if line.width > old.width:
                line.scale_to_fit_width(old.width)
            line.move_to(old).align_to(old, LEFT)
        for old, new in ((head[12:], constant), (eq1[1], first), (eq1[2], second)):
            self.play(FadeOut(old), FadeIn(new), run_time=0.7)
        self.wait(0.1)

        factors = [constant[:-1], first[0], first[7], second[1], second[9]]
        strikes = VGroup(*(Line(factor[0].get_corner(DL) + 0.06 * UL,
                                factor.get_corner(UR) + 0.06 * RIGHT,
                                color=RED, stroke_width=8).set_z_index(7)
                           for factor in factors))
        stagger(Create(line, rate_func=linear, run_time=0.4) for line in strikes)
        self.wait(0.1)

        col_sub = col_var

        def upper_bound(symbol):
            eq = MathTex(r'\lvert', symbol, '(', 'r_1', ',', 'r_2', ',',
                         r'\ldots', ',', 'r_m', ')', r'\rvert', r'\le',
                         font_size=68, stroke_width=1.5).set_z_index(4)
            VGroup(eq[0], eq[-2]).set_color(col_op)
            eq[1][0].set_color(col_psi)
            if len(eq[1]) > 1:
                eq[1][2:6].set_color(col_sub)
            for j in (3, 5, 9):
                eq[j][0].set_color(col_x)
                eq[j][1].set_color(col_m if j == 9 else col_num)
            return eq

        bound = upper_bound('f')
        derivative = upper_bound(r'f_{,i_1 i_2\ldots}')
        label = Tex(r'\sf analytic upper bound', font_size=54, stroke_width=1.5, color=RED)
        label.next_to(derivative[-1], RIGHT, buff=0.24)
        group = VGroup(derivative, label)
        if group.width > config.frame_width - 0.9:
            group.scale_to_fit_width(config.frame_width - 0.9)
            bound.scale(derivative.font_size / bound.font_size)
        lower_label = Tex(r'\sf arithmetic lower bound', font_size=label.font_size,
                          stroke_width=1.5, color=RED)
        group.set_x(0)
        mh.align_sub(group, derivative[-1], head[11], coor_mask=UP).shift(DOWN)
        mh.align_sub(bound, bound[-1], derivative[-1], coor_mask=UP)
        label_start = label.copy().next_to(bound[-1], RIGHT, buff=0.24)
        VGroup(bound, label_start).set_x(0)
        self.play(
            FadeOut(strikes, constant, first, second, run_time=0.8),
            mh.rtransform(lhs_r[0][0], bound[1][0], lhs_r[0][1], bound[2][0],
                          lhs_r[1:5], bound[3:7], lhs_r[7:], bound[7:11], run_time=1.2),
            FadeOut(lhs_r[5:7], target_position=bound[7], run_time=1.2),
            mh.fade_replace(head[11], bound[-1], run_time=1.2),
            Succession(Wait(0.5), FadeIn(bound[0], bound[-2], label_start, run_time=0.7))
        )
        self.wait(0.1)
        self.play(
            mh.rtransform(bound[0], derivative[0], bound[1][0], derivative[1][0],
                          bound[2:], derivative[2:], label_start, label),
            Succession(Wait(0.4), FadeIn(derivative[1][1:], run_time=0.8)),
            run_time=1.2
        )
        self.wait(0.1)

        # Arithmetic lower bound, centred independently.
        drop = DOWN * (derivative.height + 0.55) + UP
        lower_lhs = derivative[:-1].copy().shift(drop)
        ge = MathTex(r'\ge', font_size=derivative.font_size, stroke_width=1.5)
        ge.move_to(derivative[-1]).shift(drop)
        lower_label.next_to(ge, RIGHT, buff=0.24)
        VGroup(lower_lhs, ge, lower_label).set_x(0)
        self.play(
            VGroup(derivative, label).animate(run_time=1.2).shift(UP),
            ReplacementTransform(derivative[:-1].copy(), lower_lhs, run_time=1.2),
            Succession(Wait(0.5), FadeIn(ge, lower_label, run_time=0.7))
        )

        txt2 = Tex(r"\sf (if it doesn't vanish)", font_size=50, color=col_txt, stroke_width=1.5)
        txt2.next_to(lower_label, DOWN, buff=0.2)
        self.wait(0.1)
        self.play(FadeIn(txt2))
        self.wait(0.1)
        self.play(FadeOut(txt2))

        txt3 = MathTex(r'{\sf analytic\ upper\ bound}', r'<', r'{\sf arithmetic\ lower\ bound}', font_size=56, stroke_width=1.5)
        txt3.next_to(lower_lhs, DOWN, buff=0.8, coor_mask=UP)
        self.play(mh.rtransform(label[0].copy(), txt3[0], lower_label[0].copy(), txt3[2],
                                run_time=1.8, copy_colors=True),
                  Succession(Wait(1.2), FadeIn(txt3[1])))
        self.wait(0.1)
        self.play(FadeOut(txt3))

        eqmu = MathTex(r'\mu(a)', r'=', r'2', stroke_width=2, font_size=80)
        eqmu.move_to(txt3, coor_mask=UP)
        eqmu[0][0].set_color(col_irr)
        eqmu[0][2].set_color(col_p)
        eqmu[2].set_color(col_num)
        self.wait(0.1)
        self.play(FadeIn(eqmu))
        self.wait(1)

class EulerIdentity(ConvergenceFH):
    def construct(self):
        MathTex.set_default(stroke_width=2, font_size=120)

        eq1 = MathTex(r'e^{\pi i}', r'=', r'-1')
        txt1 = Tex(r"\sf Euler's identity", color=col_txt).set_z_index(2)
        eq2 = MathTex(r'e^{2\pi i}', r'=', r'1')
        VGroup(eq1[0][0]).set_color(col_special)
        VGroup(eq1[0][1]).set_color(col_pi)
        VGroup(eq1[0][2]).set_color(col_i)
        VGroup(eq1[2], eq2[0][1]).set_color(col_num)

        eq1.to_edge(DOWN, buff=1)
        txt1.next_to(eq1, UP, buff=0.4)
        mh.align_sub(eq2, eq2[1], eq1[1], coor_mask=UP)

        eq1 = mh.eq_shadow(eq1, bg_stroke_width=12)
        txt1 = mh.eq_shadow(txt1, bg_stroke_width=12)
        eq2 = mh.eq_shadow(eq2, bg_stroke_width=12)

        self.add(eq1, txt1)
        self.play(mh.rtransform(eq1[0][0], eq2[0][0], eq1[0][1:], eq2[0][2:],
                                eq1[1], eq2[1], eq1[2][1], eq2[2][0],
                                copy_colors=True),
                  FadeOut(eq1[2][0]),
                  Succession(Wait(0.3), FadeIn(eq2[0][1])))

        self.wait()


class PiProof(ConvergenceFH):
    bgcolor = BLACK

    def construct(self):
        col_y = col_p
        low_op = 0.5
        border_color = BLUE_D
        inset_opacity = 0.13
        col_M = col_a
        vector_lift = 0.75
        col_t = col_p

        def row(*parts):
            line = MathTex(*parts, font_size=68, stroke_width=1.5).set_z_index(4)
            for part in line:
                tex = part.tex_string
                if tex == 'f(':
                    part[0].set_color(col_psi)
                elif tex.startswith(('c_', 'b_', 'x_', 'y')):
                    part[0].set_color({'x': col_x, 'y': col_y}.get(tex[0], col_var))
                    if len(part) > 1:
                        part[1:].set_color(col_m if 'm' in tex else col_num)
            return line

        def polynomial(with_y):
            args = ('y', ',') if with_y else ()
            linear = ('b_0', 'y', '+') if with_y else ()
            quadratic = ('b_1', 'y', 'x_1', '+', 'b_2', 'y^2', '+') if with_y else ()
            head = row('f(', *args, 'x_1', ',', 'x_2', ',', r'\ldots', ',', 'x_m', ')', '=', 'c_0', '+{}')
            first = row(*linear, 'c_1', 'x_1', '+', 'c_2', 'x_2', '+', r'\cdots', '+', 'c_m', 'x_m', '+{}')
            second = row(*quadratic, 'c_{11}', 'x_1^2', '+', 'c_{12}', 'x_1', 'x_2', '+', r'\cdots')
            eq = VGroup(head, first, second).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
            eq[1:].shift(RIGHT * 0.8)
            return eq.center()

        eq1 = polynomial(False)
        eq2 = polynomial(True)
        for eq in (eq1, eq2):
            if eq.width > config.frame_width - 1:
                eq.scale_to_fit_width(config.frame_width - 1)

        self.add(eq1)
        self.play(
            mh.rtransform(eq1[0][0], eq2[0][0], eq1[0][1:], eq2[0][3:],
                          eq1[1], eq2[1][3:], eq1[2], eq2[2][7:], run_time=1.5),
            Succession(Wait(0.65), FadeIn(eq2[0][1:3], run_time=0.55)),
            Succession(Wait(0.85), FadeIn(eq2[1][:3], eq2[2][:7], run_time=0.65))
        )
        self.add(eq2)
        self.wait(0.1)

        # Restrict the variables to the exponential curve.
        log_eq = MathTex(r'\log', 'y', '=', 'x_1', '=', 'x_2', '=', r'\cdots', '=', 'x_m',
                         font_size=74, stroke_width=1.5)
        log_eq[0].set_color(col_trig)
        log_eq[1].set_color(col_y)
        log_eq.next_to(eq2, DOWN, buff=0.7).set_x(0)
        exp_eq = MathTex('y', '=', 'e^{x_1}', '=', 'e^{x_2}', '=', r'\cdots', '=', 'e^{x_m}',
                         font_size=74, stroke_width=1.5)
        exp_eq[0].set_color(col_y)
        mh.align_sub(exp_eq, exp_eq[1], log_eq[2], coor_mask=UP)
        for j in (3, 5, 9):
            log_eq[j][0].set_color(col_x)
            log_eq[j][1].set_color(col_m if j == 9 else col_num)
        for j in (2, 4, 8):
            exp_eq[j][0].set_color(col_special)
            exp_eq[j][1].set_color(col_x)
            exp_eq[j][2].set_color(col_m if j == 8 else col_num)

        diagonal = log_eq[3:].copy().set_x(0)
        self.play(FadeIn(diagonal))
        self.wait(0.1)
        self.play(mh.rtransform(diagonal, log_eq[3:], run_time=1.2),
                  Succession(Wait(0.4), FadeIn(log_eq[:3], run_time=0.8)),
                  Succession(Wait(0.4), eq2.animate(run_time=0.8).set_opacity(low_op)))
        self.wait(0.1)
        self.play(
            FadeOut(log_eq[0], run_time=0.6),
            mh.rtransform(log_eq[1:3], exp_eq[:2], log_eq[4], exp_eq[3],
                          log_eq[6:9], exp_eq[5:8], run_time=1.2),
            mh.stretch_replace(log_eq[3][:], exp_eq[2][1:], log_eq[5][:], exp_eq[4][1:],
                               log_eq[9][:], exp_eq[8][1:], run_time=1.2),
            Succession(Wait(0.5), FadeIn(*(exp_eq[j][0] for j in (2, 4, 8)), run_time=0.7))
        )
        self.add(exp_eq)
        self.wait(0.1)

        def period(k):
            line = row('y', '=', '1', r',\quad', 'x_1', '=', 'x_2', '=', r'\cdots', '=',
                       'x_m', '=', k, r'\pi', 'i')
            line[2].set_color(col_num)
            line[12].set_color(col_num)
            if k == '2n':
                line[12][1].set_color(col_x)
            line[13].set_color(col_pi)
            line[14].set_color(col_i)
            return line

        periods = [period(k) for k in ('2', '4', '6', '2n')]
        scale = min(1, (config.frame_width - 1) / periods[-1].width)
        for line in periods:
            line.scale(scale)
            mh.align_sub(line, line[1], exp_eq[1], coor_mask=UP)
        point = periods[0]
        self.play(
            mh.rtransform(exp_eq[:2], point[:2], exp_eq[3], point[5], exp_eq[5:8], point[7:10],
                          run_time=1.2),
            mh.stretch_replace(exp_eq[2][1:], point[4][:], exp_eq[4][1:], point[6][:],
                               exp_eq[8][1:], point[10][:], run_time=1.2),
            FadeOut(*(exp_eq[j][0] for j in (2, 4, 8)), run_time=0.5),
            Succession(Wait(0.55), FadeIn(point[2:4], point[11:], run_time=0.65))
        )
        self.add(point)
        self.wait(0.1)
        for target in periods[1:]:
            self.play(mh.rtransform(point[:12], target[:12], point[13:], target[13:]),
                      *mh.fade_replace(point[12][0], target[12][0]),
                      *([FadeIn(target[12][1])] if len(target[12]) > 1 else []),
                      run_time=0.7)
            point = target
            self.add(point)
            self.wait(0.1)

        def rational_row(k, first='x_1', last='x_m'):
            line = row('y', '=', '1', r',\quad', first, '=', k, 'i', r'\frac{p_1}{q_1}',
                       ',', r'\ldots', ',', last, '=', k, 'i', r'\frac{p_m}{q_m}')
            line[2].set_color(col_num)
            for j in (4, 12):
                index_color = col_num if j == 4 else col_m
                if line[j].tex_string.startswith('nr_'):
                    line[j].set_color(col_x)
                    line[j][-1].set_color(index_color)
                line[j+2][0].set_color(col_num)
                line[j+2][1:].set_color(col_x)
                line[j+3].set_color(col_i)
                frac = line[j+4]
                VGroup(frac[0], frac[3]).set_color(col_p)
                VGroup(frac[1], frac[4]).set_color(index_color)
                frac[2].set_color(col_op)
            return line

        rational = rational_row('2')
        multiple = rational_row('2n')
        labelled = rational_row('2n', 'nr_1', 'nr_m')
        row_scale = min(scale, (config.frame_width - 1) / labelled.width)
        for line in (rational, multiple, labelled):
            line.scale(row_scale).next_to(point, DOWN, buff=0.55).set_x(0)
        lift = -VGroup(eq2, point, rational).get_y() * UP
        VGroup(rational, multiple, labelled).shift(lift)
        self.play(
            VGroup(eq2, point).animate(run_time=1.2).shift(lift),
            mh.rtransform(point[:6].copy(), rational[:6], point[8].copy(), rational[10],
                          point[10:12].copy(), rational[12:14], run_time=1.2),
            Succession(Wait(0.55), FadeIn(rational[6:10], rational[11], rational[14:], run_time=0.65))
        )
        self.add(rational)
        self.wait(0.1)

        self.play(
            mh.rtransform(rational[:6], multiple[:6], rational[6][0], multiple[6][0],
                          rational[7:14], multiple[7:14], rational[14][0], multiple[14][0],
                          rational[15:], multiple[15:]),
            FadeIn(multiple[6][1], multiple[14][1]),
            run_time=1
        )
        self.add(multiple)
        self.wait(0.1)
        self.play(
            mh.rtransform(multiple[:4], labelled[:4], multiple[5:12], labelled[5:12],
                          multiple[13:], labelled[13:]),
            *mh.fade_replace(multiple[4], labelled[4]),
            *mh.fade_replace(multiple[12], labelled[12]),
            run_time=1
        )
        self.add(labelled)
        self.wait(0.1)

        # Keep the polynomial visible as a reference.
        inset = eq2.copy().set_opacity(1).scale_to_fit_width(4.7)
        border = SurroundingRectangle(inset, buff=0.18, corner_radius=0.15,
                                      color=border_color, stroke_width=5,
                                      fill_color=GREY_A, fill_opacity=inset_opacity)
        VGroup(inset, border).to_corner(UR, buff=0.3)
        self.play(ReplacementTransform(eq2, inset, run_time=1.3),
                  VGroup(point, labelled).animate(run_time=1.3).to_edge(DOWN, buff=0.35),
                  Succession(Wait(0.9), FadeIn(border, run_time=0.4)))

        curve = row('(', '1', ',', 'x_1', ',', r'\ldots', ',', 'x_m', ')')
        curve[1].set_color(col_num)
        curve.set_y(1.5)
        title = Tex(r'\sf curve point:', color=col_txt, font_size=54, stroke_width=1.5)
        title.next_to(curve, LEFT, buff=0.4)
        VGroup(title, curve).set_x(0)
        self.play(FadeIn(title, curve))
        self.wait(0.1)

        def arguments(first, last, *, with_f=False, offsets=False):
            log_term = r'\log(1+t)+'
            start = ('f', '(') if with_f else ('(',)
            u1, um = (('+u_1',), ('+u_m',)) if offsets else ((), ())
            line = row(*start, '1', '+t', ',', log_term, first, *u1,
                       ',', r'\ldots', ',', log_term, last, *um, ')')
            for part in line:
                tex = part.tex_string
                if tex == 'f':
                    part.set_color(col_psi)
                elif tex == '1':
                    part.set_color(col_num)
                elif tex == '+t':
                    part[1].set_color(col_t)
                elif tex == log_term:
                    part[:3].set_color(col_trig)
                    part[4].set_color(col_num)
                    part[6].set_color(col_t)
                elif tex.startswith(('nr_', '+u_')):
                    if tex.startswith('nr_'):
                        part[:2].set_color(col_x)
                    else:
                        part[1].set_color(col_p)
                    part[2].set_color(col_m if 'm' in tex else col_num)
            return line.scale_to_fit_width(config.frame_width - 0.9).set_y(curve.get_y())

        shifted = arguments('x_1', 'x_m')
        self.play(
            FadeOut(title, run_time=0.55),
            mh.rtransform(curve[:2], shifted[:2], curve[2], shifted[3],
                          curve[3:7], shifted[5:9], curve[7:], shifted[10:], run_time=1.4),
            Succession(Wait(0.75), FadeIn(shifted[2], shifted[4], shifted[9], run_time=0.65))
        )
        self.add(shifted)
        self.wait(0.1)

        series = row(r'\log', '(', '1', '+', 't', ')', '=', 't', '-',
                     r'\frac{t^2}{2}', '+', r'\frac{t^3}{3}', '-', r'\cdots')
        series[0].set_color(col_trig)
        series[2].set_color(col_num)
        VGroup(series[4], series[7]).set_color(col_t)
        for frac in (series[9], series[11]):
            frac[0].set_color(col_t)
            VGroup(frac[1], frac[3]).set_color(col_num)
            frac[2].set_color(col_op)
        gap = shifted.get_bottom()[1] - point.get_top()[1]
        series.scale(min(1, (gap - 0.7) / series.height))
        series.set_y(shifted.get_bottom()[1] - gap / 2)
        self.play(FadeIn(series))
        self.wait(0.1)
        self.play(FadeOut(series, run_time=0.7))
        self.wait(0.1)

        evaluated = arguments('x_1', 'x_m', with_f=True)
        self.play(mh.rtransform(shifted[:], evaluated[1:], run_time=1),
                  Succession(Wait(0.35), FadeIn(evaluated[0], run_time=0.65)))
        self.add(evaluated)
        self.wait(0.1)

        approx = arguments('nr_1', 'nr_m', with_f=True)
        self.play(
            FadeOut(point, labelled, run_time=0.9),
            mh.rtransform(evaluated[:6], approx[:6], evaluated[7:11], approx[7:11],
                          evaluated[12], approx[12], labelled[4].copy(), approx[6],
                          labelled[12].copy(), approx[11], run_time=1.3),
            FadeOut(evaluated[6], evaluated[11], run_time=0.8)
        )
        self.add(approx)
        self.wait(0.1)

        perturbed = arguments('nr_1', 'nr_m', with_f=True, offsets=True)
        self.play(
            mh.rtransform(approx[:7], perturbed[:7], approx[7:12], perturbed[8:13],
                          approx[12], perturbed[14], run_time=1.2),
            Succession(Wait(0.6), FadeIn(perturbed[7], perturbed[13], run_time=0.6))
        )
        self.add(perturbed)
        self.wait(0.1)

        # Taylor coefficients at the nth point, indexed by monomial.
        def expansion_row(*parts):
            line = row(*parts)
            for part in line:
                tex = part.tex_string
                if tex.startswith(('b_{n', 'c_{n')):
                    part[1].set_color(col_x)
                    part[2:].set_color(col_m if 'm' in tex else col_num)
                elif tex.startswith(('u_', 't')):
                    part[0].set_color(col_p if tex.startswith('u_') else col_t)
                    part[1:].set_color(col_m if 'm' in tex else col_num)
            return line

        constant = expansion_row('=', 'c_{n0}', '+{}')
        linear_terms = expansion_row('b_{n0}', 't', '+', 'c_{n1}', 'u_1', '+',
                                     'c_{n2}', 'u_2', '+', r'\cdots', '+', 'c_{nm}', 'u_m', '+{}')
        quadratic = expansion_row('b_{n1}', 't', 'u_1', '+', 'b_{n2}', 't^2', '+',
                                  'c_{n11}', 'u_1^2', '+', 'c_{n12}', 'u_1', 'u_2', '+', r'\cdots')
        expansion = VGroup(constant, linear_terms, quadratic).arrange(DOWN, aligned_edge=LEFT, buff=0.4)
        expansion[1:].shift(RIGHT * (constant[1].get_left()[0] - constant[0].get_left()[0]))
        expansion.scale(min(1, perturbed.width / expansion.width))
        expansion.next_to(perturbed, DOWN, aligned_edge=LEFT, buff=0.5)
        self.play(FadeIn(expansion))
        self.wait(0.1)

        # The linear map from polynomial coefficients to Taylor coefficients.
        def entries(poly):
            return [part for line in poly for part in line
                    if part.tex_string.startswith(('c_', 'b_')) or part.tex_string == r'\cdots']

        def vector(parts):
            tokens = ['(']
            for part in parts:
                tokens.extend((part.tex_string, ','))
            tokens[-1] = ')'
            return expansion_row(*tokens)

        original_coeffs = entries(inset)
        local_coeffs = entries(expansion)
        top = vector(original_coeffs)
        bottom = vector(local_coeffs)
        factor = (config.frame_width - 0.9) / bottom.width
        bottom.scale(factor).to_edge(DOWN, buff=0.85)
        top.scale(factor).set_y(0.25)
        for a, b in zip(top, bottom):
            a.set_x(b.get_x())

        VGroup(top, bottom).shift(UP * vector_lift)
        arrow = Arrow(top.get_bottom(), bottom.get_top(), buff=0.25,
                      color=RED, stroke_width=9, tip_length=0.32)
        remainder = VGroup(*(part for line in expansion for part in line if part not in local_coeffs))
        self.play(
            FadeOut(perturbed, remainder, run_time=0.8),
            *[ReplacementTransform(a.copy(), b, run_time=1.5)
              for a, b in zip(original_coeffs, top[1::2])],
            *[ReplacementTransform(a, b, run_time=1.5)
              for a, b in zip(local_coeffs, bottom[1::2])],
            Succession(Wait(0.85), FadeIn(top[::2], bottom[::2], arrow, run_time=0.65))
        )
        self.add(top, bottom)
        self.wait(0.1)
        linear_label = Tex(r'\sf linear', color=col_txt, font_size=64, stroke_width=1.5)
        linear_label.next_to(arrow, RIGHT, buff=0.25)
        self.play(FadeIn(linear_label))
        self.wait(0.1)

        matrix_label = MathTex(r'{\sf matrix}\,', 'M', font_size=64, stroke_width=1.5)
        matrix_label[0].set_color(col_txt)
        matrix_label[1].set_color(col_M)
        matrix_label.next_to(arrow, RIGHT, buff=0.25)
        self.play(FadeOut(linear_label), FadeIn(matrix_label), run_time=0.8)
        self.wait(0.1)

        omitted = {'b_{n0}', 'c_{n2}', 'b_{n1}', 'c_{n12}'}
        indices = [j for j, part in enumerate(bottom) if part.tex_string in omitted]
        strikes = VGroup(*(Line(bottom[j].get_corner(DL) + 0.04 * DL,
                                bottom[j].get_corner(UR) + 0.04 * UR,
                                color=RED, stroke_width=6).set_z_index(6) for j in indices))
        self.play(LaggedStart(*(Create(line, rate_func=linear, run_time=0.35)
                               for line in strikes), lag_ratio=0.65))
        self.wait(0.25)
        self.play(FadeOut(strikes, *(bottom[j:j+2] for j in indices)), run_time=0.7)
        self.wait(0.1)

        determinant = MathTex(r'\det', 'M', r'\ne', '0', font_size=64, stroke_width=1.5)
        determinant[0].set_color(col_op)
        determinant[1].set_color(col_M)
        determinant[3].set_color(col_num)
        determinant.next_to(arrow, RIGHT, buff=0.25)
        determinant.shift(UP * (matrix_label[1].get_y() - determinant[1].get_y()))
        self.play(mh.fade_replace(matrix_label[0], determinant[0], corr_mask=RIGHT),
                  mh.rtransform(matrix_label[1], determinant[1]),
                  Succession(Wait(0.4), FadeIn(determinant[2:], run_time=0.6)))
        self.add(determinant)
        self.wait(0.1)

        # Keep det M centred as the bound appears on the right.
        remaining = VGroup(*(part for j, part in enumerate(bottom)
                             if j not in indices and j - 1 not in indices))
        centred = determinant.copy().scale(1.15)
        centred.shift(-centred[:2].get_center())
        self.play(FadeOut(top, remaining, arrow),
                  ReplacementTransform(determinant, centred), run_time=1.2)
        self.wait(0.1)

        bar = MathTex(r'\vert', color=col_op, font_size=centred.font_size, stroke_width=1.5)
        bars = VGroup(bar.copy().next_to(centred[:2], LEFT, buff=0.08),
                      bar.next_to(centred[:2], RIGHT, buff=0.08))
        ge = MathTex(r'\ge', font_size=centred.font_size, stroke_width=1.5).move_to(centred[2])
        ge.next_to(bars, RIGHT, buff=0.22, coor_mask=RIGHT)

        def bound_label(first_line):
            return VGroup(*(Tex(r'\sf ' + line, color=RED, font_size=72, stroke_width=1.5)
                            for line in (first_line, 'bound'))).arrange(DOWN, buff=0.12)

        lower = bound_label('arithmetic lower')
        upper = bound_label('analytic upper')
        label_width = config.frame_x_radius - ge.get_right()[0] - 0.55
        scale = min(1, label_width / max(lower.width, upper.width))
        lower.scale(scale).next_to(ge, RIGHT, buff=0.2).set_y(0)
        self.play(mh.fade_replace(centred[2], ge), FadeOut(centred[3]),
                  Succession(Wait(0.25), FadeIn(lower, bars, run_time=0.75)))
        self.wait(0.1)

        ge_left = ge.copy().set_x(-ge.get_x())
        upper.scale(scale).next_to(ge_left, LEFT, buff=0.2).set_y(0)
        self.play(FadeIn(upper, ge_left))
        self.wait(0.1)

        bounds = VGroup(upper, ge_left, bars, centred[:2], ge, lower)

        def approximation(j):
            eq = MathTex(r'\bigg|', r'\pi', '-', r'\frac{p_%s}{q_%s}' % (j, j),
                         r'\bigg|', '<', r'\frac{1}{q_%s^r}' % j, font_size=72, stroke_width=1.5)
            frac, rhs = eq[3], eq[6]
            eq[1].set_color(col_pi)
            VGroup(eq[0], eq[4], frac[2], rhs[1]).set_color(col_op)
            VGroup(frac[0], frac[3], rhs[2]).set_color(col_p)
            VGroup(frac[1], frac[4], rhs[4]).set_color(col_num if j == '1' else col_m)
            rhs[0].set_color(col_num)
            rhs[3].set_color(col_irr)
            return eq

        dots = MathTex(r'\cdots', font_size=72, stroke_width=1.5)
        approximations = VGroup(approximation('1'), dots, approximation('m')).arrange(RIGHT, buff=0.55)
        approximations.scale_to_fit_width(config.frame_width * 0.78).set_y(-1.05)
        exponent = MathTex('r', '>', '2', font_size=80, stroke_width=1.5)
        exponent[0].set_color(col_irr)
        exponent[2].set_color(col_num)
        exponent.next_to(approximations, DOWN, buff=0.45)

        growth = MathTex('(', r'\textsf{fast growth:}\;', 'q_1', r'\ll', 'q_2', r'\ll',
                         'q_3', r'\ll', r'\cdots', ')', font_size=70, stroke_width=1.5)
        growth[1].set_color(col_txt)
        for term in growth[2:7:2]:
            term[0].set_color(col_p)
            term[1].set_color(col_num)
        growth.move_to(exponent)

        self.play(bounds.animate.shift(UP * 0.95),
                  Succession(Wait(0.25), FadeIn(approximations)), run_time=1.25)
        self.wait(0.1)
        self.play(FadeIn(exponent))
        self.wait(0.1)
        self.play(FadeOut(exponent), FadeIn(growth))
        self.wait(0.1)

        less = MathTex('<', font_size=ge.font_size, stroke_width=1.5).move_to(approximations)
        upper_copy = upper.copy().next_to(less, LEFT, buff=0.35)
        lower_copy = lower.copy().next_to(less, RIGHT, buff=0.35)
        self.play(
            FadeOut(approximations, growth, run_time=0.8),
            ReplacementTransform(upper.copy(), upper_copy, run_time=1.2),
            ReplacementTransform(lower.copy(), lower_copy, run_time=1.2),
            Succession(Wait(0.55), FadeIn(less, run_time=0.65))
        )
        self.wait(0.1)

        comparison = VGroup(upper_copy, less, lower_copy, exponent)
        conclusion = MathTex(r'\mu', '(', r'\pi', ')', '=', '2', font_size=100, stroke_width=2)
        conclusion[0].set_color(col_irr)
        conclusion[2].set_color(col_pi)
        conclusion[5].set_color(col_num)
        conclusion.set_y(comparison.get_y())
        self.play(FadeOut(upper_copy, lower_copy, less, run_time=0.8))
        self.wait(0.1)
        self.play(FadeIn(conclusion, run_time=0.9))
        self.wait()


class IneffectiveBound(ConvergenceFH):
    def construct(self):
        MathTex.set_default(font_size=80, stroke_width=1.5)
        eq1 = MathTex(r'\left\lvert\pi-\frac{p}{q}\right\rvert', r'<', r'\frac1{q^{\frac52} }').set_z_index(2)
        i = 4
        eq1 = VGroup(eq1[0][:i], eq1[0][i:-i], eq1[0][-i:], *eq1[1:])
        txt1 = Tex(r'\sf finitely often', color=col_txt, font_size=80)
        txt2 = Tex(r'\sf but could happen ', r'1000', r's of times', color=col_txt)
        eq2 = MathTex(r'\frac1{n^3\sin^2 n}', r'>', r'1').set_z_index(2)
        txt3 = Tex(r'\sf for ', r'$n_1 \ll n_2 \ll n_3 \ll n_4 \ll \cdots$')
        eq3 = MathTex(r'\sum_{n=1}^\infty', r'\frac1{n^3\sin^2 n}', r'\approx', r'30.31').set_z_index(2)
        eq4 = MathTex(r'{}\approx{}', r'?', color=RED).set_z_index(2)
        VGroup(eq1[0], eq1[2], eq1[4][1], eq1[4][-2],
               eq2[0][1], eq3[0][1]).set_color(col_op)
        VGroup(eq1[1][0]).set_color(col_pi)
        VGroup(eq1[1][2::2], eq1[4][-4], eq2[0][2], eq2[0][-1],
               txt3[1][0:-3:3], eq3[0][2]).set_color(col_x)
        VGroup(eq1[4][-3::2], eq1[4][0], eq2[0][0], eq2[0][3], eq2[0][7], eq2[2],
               txt3[1][1:-3:3], eq3[0][-1], eq3[3]).set_color(col_num)
        txt3[0].set_color(col_txt)
        eq2[0][4:7].set_color(col_trig)
        eq3[0][0].set_color(col_special)

        eq1.to_edge(DOWN, buff=1.)
        txt1.next_to(eq1, UP, buff=0.)
        mh.align_sub(txt2, txt2[0][0], txt1[0][0], coor_mask=UP)
        # eq2.move_to(eq1, coor_mask=UP)
        eq2.next_to(txt2, DOWN, buff=0.1)
        txt3.to_edge(DOWN, buff=0.4)
        mh.align_sub(eq3, eq3[1], eq2[0], coor_mask=UP)
        mh.align_sub(eq4, eq4[0], eq3[2])
        eq4[1].move_to(eq3[3], coor_mask=RIGHT)
        rect = SurroundingRectangle(eq1, stroke_width=0, stroke_opacity=0,
                                    fill_color=BLACK, fill_opacity=0.6, corner_radius=0.2,
                                    buff=0.2)
        rect2 = SurroundingRectangle(eq3, stroke_width=0, stroke_opacity=0,
                                    fill_color=BLACK, fill_opacity=0.6, corner_radius=0.2,
                                    buff=0.2)
        txt1 = mh.eq_shadow(txt1)
        txt2 = mh.eq_shadow(txt2)
        txt3 = mh.eq_shadow(txt3)
        self.add(rect, eq1)
        self.play(FadeIn(txt1))
        self.wait(0.1)
        self.play(FadeOut(txt1), FadeIn(txt2))
        self.play(FadeOut(eq1), FadeIn(eq2))
        self.play(FadeIn(txt3))
        self.wait(0.1)
        self.play(FadeOut(txt2, txt3),
                  mh.rtransform(eq2[0], eq3[1], rect, rect2, copy_colors=True),
                  mh.fade_replace(eq2[1], eq3[2]),
                  FadeOut(eq2[2]),
                  Succession(Wait(0.3), FadeIn(eq3[0], eq3[3])))
        self.wait(0.1)
        self.play(FadeOut(eq3[3]), FadeIn(eq4[1]))

        self.wait()