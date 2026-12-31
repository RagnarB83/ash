from ash.interfaces.interface_ORCA import get_orca_plot_menu


def test_orca_plot_menu_orca6():
    menu = """
       4 - Enter number of grid intervals
       5 - Select output file format
      11 - Generate the plot
      12 - exit this program
"""
    assert get_orca_plot_menu(menu) == {"format": 5, "generate": 11, "exit": 12}


def test_orca_plot_menu_orca7():
    menu = """
       4 - Enter number of grid intervals
       5 - Enter grid boundaries
       6 - Select output file format
      12 - Generate the plot
      13 - exit this program
"""
    assert get_orca_plot_menu(menu) == {"format": 6, "generate": 12, "exit": 13}
