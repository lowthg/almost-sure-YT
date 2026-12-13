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
